import assert from "node:assert/strict";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText, type Api, type Model } from "@earendil-works/pi-ai";
import { buildSessionProjection, convertToLlm, type ExtensionContext, type SessionEntry } from "@earendil-works/pi-coding-agent";
import {
	filterHiddenDeclarations,
	hiddenToolNames,
	latestRequestSnapshot,
	payloadDigest,
	REQUEST_SNAPSHOT_TYPE,
	requestSnapshot,
	restoreRequestFromSession,
	transcriptAtSnapshot,
	transcriptPatch,
	type RequestSnapshot,
} from "../session-restore.ts";

const fakeModel = { provider: "magpie", id: "claude/test", api: "openai-completions", maxTokens: 16000 } as Model<Api>;
const user = (text: string, timestamp: number) => ({ role: "user", content: [{ type: "text", text }], timestamp }) as AgentMessage;
const system = (tools: string[], timestamp = 1) =>
	({
		role: "system",
		content: "",
		sections: { tools: "listed" },
		toolsAdded: tools.map((name) => ({ name, description: name, parameters: { type: "object" } })),
		timestamp,
	}) as AgentMessage;
const messageEntry = (id: string, parentId: string | null, message: AgentMessage, timestamp: string) =>
	({ type: "message", id, parentId, timestamp, message }) as SessionEntry;
const snapshotEntry = (id: string, parentId: string | null, data: RequestSnapshot, timestamp = "2026-01-01T00:00:10.000Z") =>
	({ type: "custom", id, parentId, timestamp, customType: REQUEST_SNAPSHOT_TYPE, data }) as SessionEntry;
const compaction = (id: string, parentId: string | null) =>
	({ type: "compaction", id, parentId, timestamp: "2026-01-01T00:00:20.000Z", summary: "s", firstKeptEntryId: "a", tokensBefore: 10 }) as SessionEntry;
const snapshot = (digest = "abc"): RequestSnapshot => ({
	version: 1,
	provider: "magpie",
	model: "claude/test",
	thinkingLevel: "high",
	hiddenTools: ["ask_user_question"],
	digest,
});

test("the latest snapshot wins, and a compaction after it invalidates it", () => {
	const first = snapshotEntry("s1", null, snapshot("one"));
	const second = snapshotEntry("s2", "s1", snapshot("two"));
	assert.equal(latestRequestSnapshot([first, second])?.entry.id, "s2");
	assert.equal(latestRequestSnapshot([first, second, compaction("c", "s2")]), undefined);
	const third = snapshotEntry("s3", "c", snapshot("three"));
	assert.equal(latestRequestSnapshot([first, second, compaction("c", "s2"), third])?.entry.id, "s3");
	const malformed = snapshotEntry("s4", "s3", { ...snapshot("bad"), version: 2 as 1 });
	assert.equal(latestRequestSnapshot([first, second, malformed]), undefined);
});

test("payload digests ignore key order, output limits and cache breakpoints, and catch real changes", () => {
	const base = {
		model: "m",
		max_tokens: 100,
		messages: [{ role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] }],
		tools: [{ type: "function", function: { name: "read" } }],
	};
	const equivalent = {
		tools: [{ function: { name: "read" }, type: "function" }],
		messages: [{ content: [{ text: "hi", type: "text" }], role: "user" }],
		max_completion_tokens: 500,
		model: "m",
	};
	assert.equal(payloadDigest(base), payloadDigest(equivalent));
	assert.notEqual(payloadDigest(base), payloadDigest({ ...base, messages: [{ role: "user", content: "edited" }] }));
	assert.notEqual(payloadDigest(base), payloadDigest({ ...base, tools: [{ type: "function", function: { name: "write" } }] }));
	assert.notEqual(payloadDigest(base), payloadDigest({ ...base, model: "other" }));
});

test("hidden tools are the declarations in the transcript that the provider did not send", () => {
	const transcript = [system(["read", "ask_user_question", "grep"])];
	const payload = {
		messages: [],
		tools: [{ type: "function", function: { name: "read" } }, { name: "grep" }],
	};
	assert.deepEqual(hiddenToolNames(payload, transcript), ["ask_user_question"]);
	assert.deepEqual(hiddenToolNames({ messages: [] }, transcript), ["ask_user_question", "grep", "read"]);
	assert.deepEqual(hiddenToolNames({ messages: [], tools: [] }, []), []);

	const removed = { ...system(["read", "ask_user_question"]), toolsRemoved: [{ name: "ask_user_question" }] };
	const filtered = filterHiddenDeclarations([removed], ["ask_user_question"]);
	assert.deepEqual(filtered[0].role === "system" ? filtered[0].toolsAdded : undefined, [
		{ name: "read", description: "read", parameters: { type: "object" } },
	]);
	assert.deepEqual(filtered[0].role === "system" ? filtered[0].toolsRemoved : undefined, undefined);
	const untouched = [user("hi", 1)];
	assert.equal(filterHiddenDeclarations(untouched, []), untouched);
});

test("tools the request declares in the conversation or with another casing are not hidden", () => {
	const transcript = [system(["read", "edit"]), user("hi", 2), { role: "system", content: "", toolsAdded: [{ name: "late", description: "late", parameters: {} }], timestamp: 3 } as AgentMessage];
	const inPlace = {
		"Chat Completions": { messages: [{ role: "system", tools: [{ type: "function", function: { name: "late" } }] }], tools: [{ type: "function", function: { name: "read" } }] },
		Responses: { input: [{ type: "additional_tools", role: "developer", tools: [{ type: "function", name: "read" }, { type: "function", name: "late" }] }] },
		"Anthropic OAuth": { messages: [{ role: "system", content: [{ type: "tool_addition", tool: { type: "tool_definition", definition: { name: "late" } } }] }], tools: [{ name: "Read" }] },
	};
	for (const [api, payload] of Object.entries(inPlace)) assert.deepEqual(hiddenToolNames(payload, transcript), ["edit"], api);

	const removed = { role: "system", content: "", toolsRemoved: [{ name: "edit" }], timestamp: 4 } as AgentMessage;
	assert.deepEqual(hiddenToolNames(inPlace.Responses, [...transcript, removed]), [], "a removed tool isn't hidden, so its removal is replayed");
});

test("a notice added after this extension saw the transcript is restored from the payload", async () => {
	const notice = "\n\n[pi-repl-mode] The persistent Node.js REPL stayed alive across compaction.";
	const entries = [
		messageEntry("sys", null, system(["read", "codemode"]), "2026-01-01T00:00:00.000Z"),
		messageEntry("u1", "sys", user("old", 2), "2026-01-01T00:00:01.000Z"),
		messageEntry("u2", "u1", user("kept", 3), "2026-01-01T00:00:02.000Z"),
		{ type: "compaction", id: "c", parentId: "u2", timestamp: "2026-01-01T00:00:03.000Z", summary: "SUMMARY", firstKeptEntryId: "u2", tokensBefore: 10 } as SessionEntry,
	];
	const transcript = buildSessionProjection(entries).messages;
	const shapes: Record<string, (text: string) => unknown> = {
		string: (text) => text,
		text: (text) => [{ type: "text", text }],
		input_text: (text) => [{ type: "input_text", text }],
	};
	for (const [name, content] of Object.entries(shapes)) {
		const serialize = (messages: AgentMessage[]) => ({
			model: "claude/test",
			messages: convertToLlm(messages).flatMap((message) => (message.role === "system" ? [] : [{ role: message.role, content: content(contentText(message.content)) }])),
			tools: [{ type: "function", function: { name: "codemode" } }],
		});
		const sent = serialize(transcript.map((message) => (message.role === "compactionSummary" ? { ...message, summary: message.summary + notice } : message)));
		const data = requestSnapshot(fakeModel, "high", sent, transcript, transcript);
		assert.equal(data?.checkpointNotice, notice, name);
		assert.equal(data.transcriptPatch, undefined, name);

		const restore = (snapshotData: RequestSnapshot) => {
			const branch = [...entries, snapshotEntry("s", "c", snapshotData)];
			return restoreRequestFromSession({
				model: fakeModel,
				sessionManager: { getBranch: () => branch, getSessionId: () => "session-1" },
				modelRegistry: {
					streamSimple: (_model: Model<Api>, context: { messages: AgentMessage[] }, options: { onPayload: (params: unknown) => void }) => {
						assert.throws(() => options.onPayload(serialize(context.messages)));
						return { result: async () => ({ stopReason: "error" }) };
					},
				},
			} as unknown as ExtensionContext);
		};
		const restored = await restore(data);
		assert.ok(!("reason" in restored), name);
		assert.deepEqual(restored.payload, sent, name);
		assert.deepEqual(restored.transcript, transcript, name);
		assert.ok("reason" in (await restore({ ...data, checkpointNotice: "\n\nedited" })), "a different notice fails the digest");
	}
	assert.equal(requestSnapshot(fakeModel, "high", { messages: [{ role: "user", content: "edited" }] }, transcript, transcript)?.checkpointNotice, undefined);
});

test("a transcript patch restores a notice a context hook appended to the checkpoint", () => {
	const projected = [system(["read"]), user("hello", 2), user("next", 3)];
	const longSummary = "summary ".repeat(1000).trim();
	const replaced = projected.map((message, index) =>
		index === 1 && message.role === "user" ? ({ role: "compactionSummary", summary: longSummary, tokensBefore: 10, timestamp: 2 } as AgentMessage) : message,
	);
	replaced[1] = { ...replaced[1], summary: `${longSummary}\n\nTRANSIENT NOTICE` } as AgentMessage;
	const appended = [...replaced, user("new only in the request", 4)];

	const patch = transcriptPatch(projected, appended);
	assert.ok(patch);
	const holder = { messages: appended };
	const data = requestSnapshot(fakeModel, "high", holder, appended, projected);
	assert.ok(data?.transcriptPatch);
	assert.ok(data.transcriptPatch.length < 500, "only the changed suffix is stored");

	const entries = [
		messageEntry("sys", null, projected[0], "2026-01-01T00:00:00.000Z"),
		messageEntry("u1", "sys", projected[1], "2026-01-01T00:00:01.000Z"),
		messageEntry("u2", "u1", projected[2], "2026-01-01T00:00:02.000Z"),
		snapshotEntry("s", "u2", data),
	];
	assert.deepEqual(transcriptAtSnapshot(entries, entries.length - 1, data?.transcriptPatch), appended);
	assert.deepEqual(transcriptAtSnapshot(entries, entries.length - 1), projected);
	assert.equal(transcriptAtSnapshot(entries, entries.length - 1, "not a patch"), undefined);
});

test("a saved request is rebuilt from the session, verified, and keeps the full transcript", async () => {
	const fullTranscript = [system(["read", "ask_user_question"]), user("hello", 2)];
	const payload = { model: "claude/test", max_tokens: 100, messages: [{ role: "user", content: "hello" }], tools: [{ type: "function", function: { name: "read" } }] };
	const data = requestSnapshot(fakeModel, "high", payload, fullTranscript, fullTranscript);
	assert.ok(data);
	assert.equal(requestSnapshot({ ...fakeModel, api: "claude-bridge" } as Model<Api>, "high", payload, fullTranscript, fullTranscript), undefined);
	const entries = [
		messageEntry("sys", null, fullTranscript[0], "2026-01-01T00:00:00.000Z"),
		messageEntry("u", "sys", fullTranscript[1], "2026-01-01T00:00:01.000Z"),
		snapshotEntry("s", "u", data, "2026-01-01T00:00:05.000Z"),
	];
	let seenContext: { messages: Array<{ role?: string; toolsAdded?: Array<{ name: string }> }> } | undefined;
	let seenOptions: { reasoning?: string; sessionId?: string; fetch?: unknown } | undefined;
	let calls = 0;
	const rebuilt = { ...payload, max_tokens: 999 };
	const ctx = {
		model: fakeModel,
		cwd: "O:/work",
		sessionManager: { getBranch: () => entries, getSessionId: () => "session-1" },
		modelRegistry: {
			streamSimple: (_model: Model<Api>, context: typeof seenContext, options: typeof seenOptions & { onPayload?: (params: unknown) => void }) => {
				calls++;
				seenContext = context;
				seenOptions = options;
				try {
					options?.onPayload?.(rebuilt);
				} catch {
					// The dry run stops at the payload callback before any request is sent.
				}
				return { result: async () => ({ stopReason: "error", errorMessage: "dry" }) };
			},
		},
	} as unknown as ExtensionContext;

	const restored = await restoreRequestFromSession(ctx, {});
	assert.ok(!("reason" in restored));
	assert.equal(calls, 1);
	assert.deepEqual(restored.transcript, fullTranscript);
	assert.equal(restored.payload.max_tokens, 999);
	assert.equal(restored.thinkingLevel, "high");
	assert.equal(restored.at, Date.parse("2026-01-01T00:00:05.000Z"));
	assert.equal(seenOptions?.reasoning, "high");
	assert.equal(seenOptions?.sessionId, "session-1");
	const sentSystem = seenContext?.messages.find((message) => message.role === "system");
	assert.deepEqual(sentSystem?.toolsAdded?.map((tool) => tool.name), ["read"]);

	const wrongModel = await restoreRequestFromSession({ ...ctx, model: { ...fakeModel, id: "claude/other" } } as unknown as ExtensionContext, {});
	assert.deepEqual(wrongModel, { reason: "the selected model differs from the saved request" });
	const malformed = [entries[0], entries[1], snapshotEntry("bad", "u", { ...data, transcriptPatch: "not a patch" }, "2026-01-01T00:00:05.000Z")];
	const badCtx = { ...ctx, sessionManager: { getBranch: () => malformed, getSessionId: () => "session-1" } } as unknown as ExtensionContext;
	assert.deepEqual(await restoreRequestFromSession(badCtx, {}), { reason: "the saved transcript is invalid" });
	assert.equal(calls, 1);
});
