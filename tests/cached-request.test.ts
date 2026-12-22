import assert from "node:assert/strict";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText } from "@earendil-works/pi-ai";
import { convertToLlm, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { checkpointSummary, keptStart, summaryPayload, trailingMessages, withKimiLongCache, withSharedPrefixCache } from "../cached-request.ts";

const user = (text: string, timestamp: number) => ({ role: "user", content: text, timestamp }) as AgentMessage;
const entry = (id: string, message: AgentMessage) => ({ type: "message", id, parentId: null, timestamp: "", message }) as SessionEntry;
const none = new Set<string>();
const reason = (result: ReturnType<typeof summaryPayload>) => ("reason" in result ? result.reason : undefined);

test("a summary request that only appends turns and moves the cache breakpoint is sent as Pi built it", () => {
	const captured = {
		model: "m",
		system: [{ type: "text", text: "sys", cache_control: { type: "ephemeral" } }],
		max_tokens: 100,
		messages: [
			{ role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] },
			{ role: "system", content: [], output_config: { effort: "high" } },
		],
	};
	const rebuilt = {
		...captured,
		max_tokens: 90,
		messages: [
			{ role: "user", content: [{ type: "text", text: "hi" }] },
			{ role: "assistant", content: [{ type: "text", text: "hello" }] },
			{ role: "user", content: [{ type: "text", text: "summarize", cache_control: { type: "ephemeral" } }] },
		],
	};
	assert.deepEqual(summaryPayload(rebuilt, { payload: captured, key: "messages" }, undefined, none), { payload: rebuilt, sharedPrefix: false });
});

test("a changed message or request field is reported with the text around the change, and nothing is sent", () => {
	const prefix = { payload: { model: "m", messages: [{ role: "user", content: "hi" }] }, key: "messages" };
	assert.deepEqual(
		summaryPayload({ model: "m", messages: [{ role: "user", content: "edited" }, { role: "user", content: "x" }] }, prefix, undefined, none),
		{ reason: "message 0 differs", captured: '{"role":"user","content":"hi"}', rebuilt: '{"role":"user","content":"edited"}', sharedPrefix: false },
	);
	assert.deepEqual(
		summaryPayload({ model: "other", messages: [...prefix.payload.messages, { role: "user", content: "x" }] }, prefix, undefined, none),
		{ reason: 'request field "model" differs', captured: '"m"', rebuilt: '"other"', sharedPrefix: false },
	);
	assert.deepEqual(summaryPayload("not a payload", prefix, undefined, none), { reason: "the provider payload is not an object", sharedPrefix: false });
});

test("trailing messages are the branch entries after the captured transcript", () => {
	const prompt = user("fix the bug", 1);
	const reply = { role: "assistant", content: [{ type: "text", text: "done" }], timestamp: 2 } as AgentMessage;
	const entries = [
		entry("a", prompt),
		{ type: "label", id: "l", parentId: "a", timestamp: "", targetId: "a", label: "x" } as SessionEntry,
		entry("b", reply),
	];
	assert.deepEqual(trailingMessages(entries, [prompt]), { messages: [reply] });
});

test("extension messages after the captured request are trailing, and one that ended it is found by its content and stamp", () => {
	const notice = (id: string, text: string, at: string) =>
		({ type: "custom_message", id, parentId: null, timestamp: at, customType: "subagent-notify", content: text, display: true }) as SessionEntry;
	const reply = { role: "assistant", content: [{ type: "text", text: "noted" }], timestamp: Date.parse("2026-10-21T10:00:06.000Z") } as AgentMessage;
	const entries = [entry("u", user("go", 1)), notice("c1", "run done", "2026-10-21T10:00:05.000Z"), entry("a", reply), notice("c2", "run done", "2026-10-21T10:00:09.000Z")];
	const sent = { role: "custom", customType: "subagent-notify", content: "run done", display: true, timestamp: Date.parse("2026-10-21T10:00:04.000Z") } as AgentMessage;
	const result = trailingMessages(entries, [user("go", 1), sent]);
	assert.ok("messages" in result, JSON.stringify(result));
	assert.deepEqual(result.messages.map((message) => message.role), ["assistant", "custom"]);
});

test("fields an earlier extension added to the agent's request are sent with the summary request", () => {
	const captured = { model: "gpt", service_tier: "priority", input: [{ role: "user", content: "hi" }] };
	const input = [...captured.input, { role: "user", content: "summarize" }];
	assert.deepEqual(summaryPayload({ model: "gpt", input }, { payload: captured, key: "input" }, undefined, none), {
		payload: { model: "gpt", service_tier: "priority", input },
		sharedPrefix: false,
	});
});

test("Responses reuses the tools and effort actually sent, without relaxing the prefix check", () => {
	const read = { type: "function", name: "read" };
	const ask = { type: "function", name: "ask_user_question" };
	const code = { type: "custom", name: "codemode", description: "Run JS" };
	const tools = [read, ask, code];
	const transcript = [{ role: "system", toolsAdded: tools }, user("hi", 1)] as AgentMessage[];
	const captured = {
		tools: [ask, code],
		reasoning: { effort: "persistent", summary: "auto" },
		input: [{ role: "user", content: "hi" }],
	};
	const prefix = { key: "input", payload: captured, transcript, thinkingLevel: "xhigh" };
	const input = [...captured.input, { role: "assistant", content: "hello" }, { role: "user", content: "summarize" }];
	const rebuilt = { tools, reasoning: { effort: "xhigh", summary: "auto" }, input, max_output_tokens: 8000 };
	const build = (params: unknown) => summaryPayload(params, prefix, undefined, none);
	assert.deepEqual(build(rebuilt), { payload: { ...captured, input, max_output_tokens: 8000 }, sharedPrefix: false });
	assert.equal(rebuilt.tools.length, 3);
	assert.equal(rebuilt.reasoning.effort, "xhigh");
	for (const changed of [[read, code], [code, ask], [ask, { ...code, description: "changed" }], [ask, code, { name: "new" }]]) {
		assert.equal(reason(build({ ...rebuilt, tools: changed })), 'request field "tools" differs');
	}
	assert.equal(reason(build({ ...rebuilt, reasoning: { effort: "low", summary: "auto" } })), 'request field "reasoning" differs');
	assert.equal(reason(build({ ...rebuilt, reasoning: { effort: "xhigh", summary: "detailed" } })), 'request field "reasoning" differs');
	assert.equal(reason(build({ ...rebuilt, input: [{ role: "user", content: "edited" }, ...input.slice(1)] })), "message 0 differs");
});

test("Chat Completions reuses the tools the model saw, including nested and custom declarations", () => {
	const declared = (name: string) => ({ name, description: name, parameters: { type: "object" } });
	const read = { type: "function", function: { name: "read", description: "Read a file" } };
	const write = { type: "function", function: { name: "write", description: "Write a file" } };
	const ask = { type: "function", function: { name: "ask_user_question", description: "Ask" } };
	const code = { type: "custom", custom: { name: "codemode", description: "Run JS" } };
	const transcript = [{ role: "system", toolsAdded: [declared("read"), declared("write"), declared("ask_user_question"), declared("codemode")] }, user("hi", 1)] as AgentMessage[];
	const messages = [{ role: "user", content: [{ type: "text", text: "hi" }] }];
	const captured = { model: "m", tools: [ask, code], messages };
	const prefix = { key: "messages", payload: captured, transcript };
	const input = [...messages, { role: "assistant", content: "hello" }, { role: "user", content: [{ type: "text", text: "summarize" }] }];
	const rebuilt = { tools: [read, write, ask, code], model: "m", messages: input, max_tokens: 2000 };
	const build = (params: unknown) => summaryPayload(params, prefix, undefined, none);
	assert.deepEqual(build(rebuilt), { payload: { ...captured, messages: input, max_tokens: 2000 }, sharedPrefix: false });
	assert.equal(rebuilt.tools.length, 4);
	assert.equal(reason(build({ ...rebuilt, tools: [write, read, code, ask] })), 'request field "tools" differs');
	assert.equal(reason(build({ ...rebuilt, tools: [read, write, ask, { ...code, custom: { ...code.custom, description: "changed" } }] })), 'request field "tools" differs');
});

test("Anthropic tool declarations keep the shape and order the model saw", () => {
	const declared = (name: string) => ({ name, description: name, parameters: { type: "object" } });
	const read = { name: "read", description: "Read", input_schema: { type: "object" } };
	const ask = { name: "ask_user_question", description: "Ask", input_schema: { type: "object" } };
	const other = { name: "run", description: "Run", input_schema: { type: "object" } };
	const transcript = [{ role: "system", toolsAdded: [declared("read"), declared("ask_user_question"), declared("run")] }, user("hi", 1)] as AgentMessage[];
	const messages = [{ role: "user", content: [{ type: "text", text: "hi" }] }];
	const captured = { model: "claude", system: [{ type: "text", text: "sys" }], tools: [ask, other], messages };
	const prefix = { key: "messages", payload: captured, transcript };
	const input = [...messages, { role: "user", content: [{ type: "text", text: "summarize" }] }];
	const rebuilt = { ...captured, tools: [read, ask, other], messages: input };
	assert.deepEqual(summaryPayload(rebuilt, prefix, undefined, none), { payload: { ...captured, messages: input }, sharedPrefix: false });
	assert.equal(reason(summaryPayload({ ...rebuilt, tools: [read, other, ask] }, prefix, undefined, none)), 'request field "tools" differs');
});

test("Anthropic OAuth's tool name casing doesn't bring hidden tools back", () => {
	const transcript = [{ role: "system", content: "", toolsAdded: ["read", "edit", "codemode"].map((name) => ({ name, description: name, parameters: {} })), timestamp: 1 } as AgentMessage, user("hi", 2)];
	const sent = [{ role: "user", content: "hi" }];
	const captured = { model: "m", messages: sent, tools: [{ name: "Read" }, { name: "codemode" }] };
	const rebuilt = { model: "m", messages: [...sent, { role: "user", content: "summarize" }], tools: [{ name: "Read" }, { name: "Edit" }, { name: "codemode" }] };
	const result = summaryPayload(rebuilt, { payload: captured, key: "messages", transcript }, undefined, none);
	assert.deepEqual("payload" in result ? result.payload.tools : result.reason, captured.tools);
});

test("Chat Completions and Anthropic restore a notice a context hook appended to the checkpoint", () => {
	const checkpoint = { role: "compactionSummary", summary: "saved work", timestamp: 1, tokensBefore: 100 } as const;
	const turn = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
	const text = (summary: string) => contentText(convertToLlm([{ ...checkpoint, summary }])[0].content);
	const assistant = { role: "assistant", content: "prior" };
	const captured = { model: "m", messages: [turn(text("saved work\n\n[pi-repl-mode] REPL is still alive.")), assistant, turn("continue")] };
	const prefix = { key: "messages", payload: captured, transcript: [checkpoint, user("continue", 2)] };
	const instruction = turn("summarize");
	const messages = [turn(text("saved work")), assistant, turn("continue"), instruction];
	const build = (items: unknown[]) => summaryPayload({ model: "m", messages: items }, prefix, undefined, none);
	assert.deepEqual(build(messages), { payload: { ...captured, messages: [...captured.messages, instruction] }, sharedPrefix: false });
	assert.equal(reason(build(messages.with(0, turn(text("different"))))), "message 0 differs");
	assert.equal(reason(build(messages.with(2, turn("edited")))), "message 2 differs");
	const stringTurn = (value: string) => ({ role: "user", content: value });
	const sent = { model: "m", messages: [stringTurn(text("saved work\n\n[pi-repl-mode] REPL is still alive."))] };
	assert.deepEqual(
		summaryPayload({ model: "m", messages: [stringTurn(text("saved work")), stringTurn("summarize")] }, { key: "messages", payload: sent, transcript: [checkpoint] }, undefined, none),
		{ payload: { ...sent, messages: [...sent.messages, stringTurn("summarize")] }, sharedPrefix: false },
	);
});

test("a later context hook can append to Pi's checkpoint, not replace it or edit a user message", () => {
	const checkpoint = { role: "compactionSummary", summary: "saved work", timestamp: 1, tokensBefore: 100 } as const;
	const turn = (text: string) => ({ role: "user", content: [{ type: "input_text", text }] });
	const summary = (text: string) => turn(contentText(convertToLlm([{ ...checkpoint, summary: text }])[0].content));
	const developer = { role: "developer", content: "system" };
	const captured = { input: [developer, summary("saved work\n\n[pi-repl-mode] REPL is still alive."), turn("continue")] };
	const prefix = { key: "input", payload: captured, transcript: [checkpoint, user("continue", 2)] };
	const instruction = turn("summarize");
	const input = [developer, summary("saved work"), turn("continue"), instruction];
	const build = (items: unknown[]) => summaryPayload({ input: items }, prefix, undefined, none);
	assert.deepEqual(build(input), { payload: { input: [...captured.input, instruction] }, sharedPrefix: false });
	assert.deepEqual(input[1], summary("saved work"));
	assert.equal(reason(build(input.with(1, summary("different")))), "message 1 differs");
	assert.equal(reason(build(input.with(2, turn("edited")))), "message 2 differs");
	assert.equal(reason(summaryPayload({ input }, { ...prefix, transcript: [user("saved work", 1)] }, undefined, none)), "message 1 differs");
});

test("a GPT summary request gets the project's 12-hour prefix before it is compared with the agent's request", () => {
	const options = { ttl: "30m" };
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const summarize = { role: "user", content: [{ type: "input_text", text: "summarize" }] };
	const developer = { role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] };
	const captured = { model: "gpt-6-luna", prompt_cache_key: "pi-project", prompt_cache_options: options, input: [developer, turn] };
	const rebuilt = { model: "gpt-6-luna", prompt_cache_key: "session-1", prompt_cache_options: options, input: [{ role: "developer", content: "You are Pi." }, turn, summarize] };
	const prefix = { payload: captured, key: "input" };
	assert.deepEqual(summaryPayload(rebuilt, prefix, "pi-project", none), {
		payload: { ...captured, input: [developer, turn, summarize] },
		sharedPrefix: true,
	});
	assert.equal(reason(summaryPayload(rebuilt, prefix, undefined, none)), 'request field "prompt_cache_key" differs');
	const edited = { ...rebuilt, input: [{ role: "developer", content: "You are Pi, edited." }, turn, summarize] };
	assert.equal(summaryPayload(edited, prefix, "pi-project", none).sharedPrefix, true);
});

test("the kept start is the first kept message the request carries, with tool calls quoted and repeats counted from the end", () => {
	const call = (timestamp: number) =>
		({ role: "assistant", content: [{ type: "thinking", thinking: "..." }, { type: "toolCall", id: `t${timestamp}`, name: "bash", arguments: { command: "ls" } }], timestamp }) as AgentMessage;
	const entries = [
		{ type: "thinking_level_change", id: "k", parentId: null, timestamp: "", thinkingLevel: "high" } as SessionEntry,
		{ ...entry("a1", call(1)), parentId: "k" } as SessionEntry,
		{ ...entry("a2", call(2)), parentId: "a1" } as SessionEntry,
	];
	assert.deepEqual(keptStart(entries, "k", [user("start", 0), call(1), call(2)]), { text: '[tool call: bash {"command":"ls"}]', fromEnd: 2, count: 2 });
	const hidden = { role: "bashExecution", command: "git status", output: "", exitCode: 0, cancelled: false, truncated: false, excludeFromContext: true, timestamp: 4 } as AgentMessage;
	const afterHidden = [entry("b", hidden), { ...entry("n", user("next", 5)), parentId: "b" } as SessionEntry];
	assert.deepEqual(keptStart(afterHidden, "b", [hidden, user("next", 5)]), { text: "next", fromEnd: 1, count: 1 });
	const thinkingOnly = { role: "assistant", content: [{ type: "thinking", thinking: "..." }], timestamp: 3 } as AgentMessage;
	assert.equal(keptStart([entry("a3", thinkingOnly)], "a3", [thinkingOnly]), undefined);
});

test("a field the provider keeps out of the cached prefix may differ only when named", () => {
	const captured = { model: "gpt", tool_choice: "auto", input: [{ role: "user", content: "hi" }] };
	const rebuilt = { ...captured, tool_choice: "none", input: [...captured.input, { role: "user", content: "summarize" }] };
	const toolChoice = new Set(["tool_choice"]);
	assert.equal(reason(summaryPayload(rebuilt, { payload: captured, key: "input" }, undefined, none)), 'request field "tool_choice" differs');
	assert.deepEqual(summaryPayload(rebuilt, { payload: captured, key: "input" }, undefined, toolChoice), { payload: rebuilt, sharedPrefix: false });
	const withEffort = { ...captured, input: [...captured.input, { type: "configuration_update", reasoning: { effort: "high" } }] };
	assert.deepEqual(summaryPayload(rebuilt, { payload: withEffort, key: "input" }, undefined, toolChoice), { payload: rebuilt, sharedPrefix: false });
});

test("a branch that no longer contains the captured transcript is rejected", () => {
	assert.deepEqual(trailingMessages([entry("a", user("other branch", 5))], [user("fix the bug", 1)]), { reason: "its last message is no longer on this branch" });
	const withSummary = [
		entry("a", user("fix the bug", 1)),
		{ type: "branch_summary", id: "s", parentId: "a", timestamp: "", summary: "...", fromId: "x" } as SessionEntry,
	];
	assert.deepEqual(trailingMessages(withSummary, [user("fix the bug", 1)]), { reason: "a branch_summary entry came after it" });
});

test("a compaction entry the captured request already summarizes does not end the trailing messages", () => {
	const toolResult = user("tool output", 2);
	const call = { role: "assistant", content: [{ type: "text", text: "edit" }], timestamp: 4 } as AgentMessage;
	const compaction = (at: number) => ({ type: "compaction", id: `c${at}`, parentId: null, timestamp: new Date(at).toISOString(), summary: "s", firstKeptEntryId: "a", tokensBefore: 1 }) as SessionEntry;
	const entries = [entry("a", user("fix the bug", 1)), entry("b", toolResult), compaction(3), entry("d", call)];
	const summary = { role: "compactionSummary", summary: "s", tokensBefore: 1, timestamp: 3 } as AgentMessage;
	assert.deepEqual(trailingMessages(entries, [summary, user("fix the bug", 1), toolResult]), { messages: [call] });
	assert.deepEqual(trailingMessages(entries, [user("fix the bug", 1), toolResult]), { reason: "a compaction entry came after it" });
});

test("GPT long retention caches the system prompt for 12 hours under the project's key", () => {
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const options = { ttl: "30m" };
	const request = { model: "gpt-6-luna", prompt_cache_key: "session-1", prompt_cache_options: options, input: [{ role: "developer", content: "You are Pi." }, turn] };
	assert.deepEqual(withSharedPrefixCache(request, "pi-project"), {
		model: "gpt-6-luna",
		prompt_cache_key: "pi-project",
		prompt_cache_options: options,
		input: [{ role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] }, turn],
	});
	const uncached = { model: "gpt-6-luna", input: request.input };
	assert.equal(withSharedPrefixCache(uncached, "pi-project"), uncached);
	const noOptions = { model: "gpt-6-luna", prompt_cache_key: "session-1", input: request.input };
	assert.equal(withSharedPrefixCache(noOptions, "pi-project"), noOptions);
});

test("a Kimi request gets the 1-hour cache option only when Pi asked for its longer cache", () => {
	const messages = [{ role: "user", content: "hi" }];
	assert.deepEqual(withKimiLongCache({ model: "kimi-k3", messages, prompt_cache_retention: "24h" }), {
		model: "kimi-k3",
		messages,
		prompt_cache_retention: "24h",
		prompt_cache_options: { mode: "implicit", ttl: "1h" },
	});
	const short = { model: "kimi-k3", messages };
	assert.equal(withKimiLongCache(short), short);
});

test("the summary ends with one set of file lists, merged with the previous compaction's, even when the model copied the old ones", () => {
	const text = "## Goal\nEdit notes.\n\n<modified-files>\nold.txt\n</modified-files>";
	const fileOps = { read: new Set(["a.ts", "notes.txt"]), written: new Set<string>(), edited: new Set(["notes.txt"]) };
	const checkpoint = checkpointSummary(text, fileOps, { readFiles: ["b.ts"], modifiedFiles: ["old.txt"] });

	assert.equal(checkpoint.summary, "## Goal\nEdit notes.\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nnotes.txt\nold.txt\n</modified-files>");
	assert.deepEqual(checkpoint.readFiles, ["a.ts", "b.ts"]);
	assert.deepEqual(checkpoint.modifiedFiles, ["notes.txt", "old.txt"]);
});
