import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { Message } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

test("compaction keeps hidden tools out of Responses additional_tools without ignoring changes to visible tools", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "pcc-compact-"));
	const previous = process.env.PI_CODING_AGENT_DIR;
	process.env.PI_CODING_AGENT_DIR = dir;
	t.after(() => {
		if (previous === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = previous;
		rmSync(dir, { recursive: true, force: true });
	});
	const { default: cachedCompaction } = await import("../index.ts");
	const hooks: Record<string, (event: unknown, ctx: unknown) => unknown> = {};
	cachedCompaction({
		on: (name: string, handler: (typeof hooks)[string]) => {
			hooks[name] = handler;
		},
		registerEntryRenderer() {},
		registerCommand() {},
		appendEntry() {},
		getThinkingLevel: () => "high",
	} as unknown as ExtensionAPI);

	const tools = ["read", "ask_user_question", "codemode"].map((name) => ({ name, description: name, parameters: {} }));
	const system = { role: "system", content: "", toolsAdded: tools, timestamp: 1 };
	const user = { role: "user", content: "continue", timestamp: 2 };
	const usage = { input: 1, output: 1, cacheRead: 100, cacheWrite: 0, cost: { total: 0 } };
	const assistant = { role: "assistant", content: [{ type: "text", text: "done" }], stopReason: "stop", timestamp: Date.now(), usage };
	const branchEntries = [system, user, assistant].map((message, i) => ({ type: "message", id: String(i), parentId: i ? String(i - 1) : null, message }));
	const declarations = (tools: object[]) => ({ type: "additional_tools", role: "developer", tools });
	const payload = { input: [declarations(tools.slice(1)), user] };
	let reorder = false;
	const ctx = {
		model: { provider: "openai", api: "openai-responses", id: "test", cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } },
		sessionManager: { getBranch: () => branchEntries.slice(0, 2), getSessionFile: () => undefined, getSessionId: () => "test" },
		modelRegistry: {
			streamSimple: (_model: unknown, { messages }: { messages: Message[] }, options: { onPayload: (payload: unknown) => unknown }) => {
				const [head, ...rest] = messages;
				assert.equal(head.role, "system");
				const visible = head.toolsAdded ?? [];
				options.onPayload({ input: [declarations(reorder ? visible.toReversed() : visible), ...rest] });
				return { result: async () => assistant };
			},
		},
	};
	const compact = () => hooks.session_before_compact({
		reason: "threshold", branchEntries, signal: new AbortController().signal,
		preparation: {
			firstKeptEntryId: "1", tokensBefore: 101, settings: { reserveTokens: 1000 },
			messagesToSummarize: [system], turnPrefixMessages: [], fileOps: { read: [], written: [], edited: [] },
		},
	}, ctx);

	hooks.context_with_system({ messages: [system, user] }, ctx);
	hooks.before_provider_request({ payload }, ctx);
	assert.ok(await compact(), "the summary should reuse the captured prefix");
	assert.equal(system.toolsAdded.length, 3, "the original transcript stays intact");
	reorder = true;
	assert.equal(await compact(), undefined, "reordered visible tools still force a fallback");
});
