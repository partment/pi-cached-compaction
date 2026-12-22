import { createHash } from "node:crypto";
import { gunzipSync, gzipSync } from "node:zlib";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { getCurrentTools, type Api, type Model, type ThinkingBudgets, type ThinkingLevel } from "@earendil-works/pi-ai";
import { buildSessionProjection, convertToLlm, type ExtensionContext, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { checkpointNotice, isPlainObject, messageArrayKey, OUTPUT_LIMIT_KEYS, toolDeclarationName, type Payload } from "./cached-request.ts";

export const REQUEST_SNAPSHOT_TYPE = "cached-compaction-request";

export type FieldChange = { kind: "string"; prefix: number; suffix: number; insert: string } | { kind: "value"; value: unknown };

export interface MessageChange {
	index: number;
	value?: AgentMessage;
	fields?: Record<string, FieldChange>;
	removed?: string[];
}

export interface TranscriptPatch {
	length: number;
	changes: MessageChange[];
}

export interface RequestSnapshot {
	version: 1;
	provider: string;
	model: string;
	thinkingLevel?: string;
	hiddenTools: string[];
	digest: string;
	transcriptPatch?: string;
	checkpointNotice?: string;
}

export interface SnapshotLocation {
	index: number;
	entry: SessionEntry;
	data: RequestSnapshot;
}

export interface RestoredRequest {
	transcript: AgentMessage[];
	payload: Payload;
	thinkingLevel?: string;
	model: Model<Api>;
	at: number;
}

export interface RestoreOptions {
	thinkingBudgets?: ThinkingBudgets;
	preparePayload?: (payload: Payload) => Payload;
}

function parseSnapshot(data: unknown): RequestSnapshot | undefined {
	if (!isPlainObject(data) || data.version !== 1) return undefined;
	if (typeof data.provider !== "string" || typeof data.model !== "string" || typeof data.digest !== "string") return undefined;
	if (!Array.isArray(data.hiddenTools) || !data.hiddenTools.every((name) => typeof name === "string")) return undefined;
	if (data.thinkingLevel !== undefined && typeof data.thinkingLevel !== "string") return undefined;
	if (data.transcriptPatch !== undefined && typeof data.transcriptPatch !== "string") return undefined;
	if (data.checkpointNotice !== undefined && typeof data.checkpointNotice !== "string") return undefined;
	return {
		version: 1,
		provider: data.provider,
		model: data.model,
		thinkingLevel: data.thinkingLevel,
		hiddenTools: data.hiddenTools,
		digest: data.digest,
		transcriptPatch: data.transcriptPatch,
		checkpointNotice: data.checkpointNotice,
	};
}

function sameJson(a: unknown, b: unknown): boolean {
	return a === b || JSON.stringify(a) === JSON.stringify(b);
}

function stringChange(oldText: string, newText: string): FieldChange {
	let prefix = 0;
	while (prefix < oldText.length && prefix < newText.length && oldText[prefix] === newText[prefix]) prefix++;
	let suffix = 0;
	while (
		suffix < oldText.length - prefix &&
		suffix < newText.length - prefix &&
		oldText[oldText.length - 1 - suffix] === newText[newText.length - 1 - suffix]
	) {
		suffix++;
	}
	return { kind: "string", prefix, suffix, insert: newText.slice(prefix, newText.length - suffix) };
}

function messageChange(index: number, oldMessage: AgentMessage, newMessage: AgentMessage): MessageChange {
	if (!isPlainObject(oldMessage) || !isPlainObject(newMessage)) return { index, value: newMessage };
	const beforeRecord: Record<string, unknown> = oldMessage;
	const afterRecord: Record<string, unknown> = newMessage;
	const fields: Record<string, FieldChange> = {};
	const removed: string[] = [];
	const keys = new Set([...Object.keys(beforeRecord), ...Object.keys(afterRecord)]);
	for (const key of keys) {
		if (!(key in afterRecord) || afterRecord[key] === undefined) {
			removed.push(key);
			continue;
		}
		const before = beforeRecord[key];
		const after = afterRecord[key];
		if (sameJson(before, after)) continue;
		fields[key] = typeof before === "string" && typeof after === "string" ? stringChange(before, after) : { kind: "value", value: after };
	}
	if (Object.keys(fields).length === 0 && removed.length === 0) return { index, value: newMessage };
	return { index, fields, ...(removed.length > 0 ? { removed } : {}) };
}

export function transcriptPatch(projected: AgentMessage[], transcript: AgentMessage[]): TranscriptPatch | undefined {
	const changes: MessageChange[] = [];
	const common = Math.min(projected.length, transcript.length);
	for (let index = 0; index < common; index++) {
		if (!sameJson(projected[index], transcript[index])) changes.push(messageChange(index, projected[index], transcript[index]));
	}
	for (let index = common; index < transcript.length; index++) changes.push({ index, value: transcript[index] });
	if (changes.length === 0 && transcript.length === projected.length) return undefined;
	return { length: transcript.length, changes };
}

function encodePatch(patch: TranscriptPatch): string {
	return gzipSync(Buffer.from(JSON.stringify(patch), "utf8")).toString("base64");
}

function decodePatch(value: string): TranscriptPatch | undefined {
	try {
		const parsed: unknown = JSON.parse(gunzipSync(Buffer.from(value, "base64")).toString("utf8"));
		if (!isPlainObject(parsed) || !Array.isArray(parsed.changes)) return undefined;
		if (typeof parsed.length !== "number" || !Number.isInteger(parsed.length) || parsed.length < 0) return undefined;
		const changes: MessageChange[] = [];
		for (const raw of parsed.changes) {
			if (!isPlainObject(raw) || typeof raw.index !== "number" || !Number.isInteger(raw.index) || raw.index < 0 || raw.index >= parsed.length) return undefined;
			const change: MessageChange = { index: raw.index };
			if (raw.value !== undefined) {
				if (!isPlainObject(raw.value)) return undefined;
				change.value = raw.value as unknown as AgentMessage;
			}
			if (raw.removed !== undefined) {
				if (!Array.isArray(raw.removed) || !raw.removed.every((key) => typeof key === "string")) return undefined;
				change.removed = raw.removed;
			}
			if (raw.fields !== undefined) {
				if (!isPlainObject(raw.fields)) return undefined;
				const fields: Record<string, FieldChange> = {};
				for (const [key, field] of Object.entries(raw.fields)) {
					if (!isPlainObject(field)) return undefined;
					if (field.kind === "value") {
						fields[key] = { kind: "value", value: field.value };
					} else if (
						field.kind === "string" &&
						typeof field.prefix === "number" &&
						Number.isInteger(field.prefix) &&
						field.prefix >= 0 &&
						typeof field.suffix === "number" &&
						Number.isInteger(field.suffix) &&
						field.suffix >= 0 &&
						typeof field.insert === "string"
					) {
						fields[key] = { kind: "string", prefix: field.prefix, suffix: field.suffix, insert: field.insert };
					} else {
						return undefined;
					}
				}
				change.fields = fields;
			}
			if (change.value === undefined && change.fields === undefined && change.removed === undefined) return undefined;
			changes.push(change);
		}
		return { length: parsed.length, changes };
	} catch {
		return undefined;
	}
}

function applyMessageChange(projected: AgentMessage | undefined, change: MessageChange): AgentMessage | undefined {
	if (change.value !== undefined) return change.value;
	if (!projected || !isPlainObject(projected)) return undefined;
	const next: Record<string, unknown> = { ...projected };
	for (const key of change.removed ?? []) delete next[key];
	for (const [key, field] of Object.entries(change.fields ?? {})) {
		if (field.kind === "value") {
			next[key] = field.value;
			continue;
		}
		const before = next[key];
		if (typeof before !== "string" || field.prefix + field.suffix > before.length) return undefined;
		const suffix = field.suffix > 0 ? before.slice(before.length - field.suffix) : "";
		next[key] = before.slice(0, field.prefix) + field.insert + suffix;
	}
	return next as unknown as AgentMessage;
}

// Lowercase names of every tool the request declares: the top-level list, plus tools some
// models take in the conversation. Anthropic OAuth requests change the names' casing.
function sentToolNames(payload: Payload): Set<string> {
	const names = new Set<string>();
	const add = (tools: unknown) => {
		if (!Array.isArray(tools)) return;
		for (const tool of tools) {
			const name = toolDeclarationName(tool);
			if (name !== undefined) names.add(name.toLowerCase());
		}
	};
	add(payload.tools);
	const key = messageArrayKey(payload);
	for (const item of key ? (payload[key] as unknown[]) : []) {
		if (!isPlainObject(item)) continue;
		add(item.tools);
		if (Array.isArray(item.content)) add(item.content.map((block) => (isPlainObject(block) && isPlainObject(block.tool) ? block.tool.definition : undefined)));
	}
	return names;
}

export function hiddenToolNames(payload: Payload, transcript: AgentMessage[]): string[] {
	const sent = sentToolNames(payload);
	return getCurrentTools(convertToLlm(transcript)).map((tool) => tool.name).filter((name) => !sent.has(name.toLowerCase())).sort();
}

export function filterHiddenDeclarations(transcript: AgentMessage[], hiddenTools: readonly string[]): AgentMessage[] {
	if (hiddenTools.length === 0) return transcript;
	const hidden = new Set(hiddenTools);
	return transcript.map((message) => {
		if (message.role !== "system" || (!message.toolsAdded && !message.toolsRemoved)) return message;
		const { toolsAdded, toolsRemoved, ...rest } = message;
		const added = toolsAdded?.filter((tool) => !hidden.has(tool.name)) ?? [];
		const removed = toolsRemoved?.filter((tool) => !hidden.has(tool.name)) ?? [];
		return {
			...rest,
			...(added.length > 0 ? { toolsAdded: added } : {}),
			...(removed.length > 0 ? { toolsRemoved: removed } : {}),
		};
	});
}

// Append the saved notice to the leading checkpoint, as the later context hook did.
export function withCheckpointNotice(transcript: AgentMessage[], notice: string | undefined): AgentMessage[] {
	const index = transcript.findIndex((message) => message.role !== "system");
	const checkpoint = transcript[index];
	if (!notice || checkpoint?.role !== "compactionSummary") return transcript;
	return transcript.with(index, { ...checkpoint, summary: checkpoint.summary + notice });
}

function sortForDigest(value: unknown): unknown {
	if (Array.isArray(value)) return value.map((item) => sortForDigest(item));
	if (!isPlainObject(value)) return value;
	const sorted: Record<string, unknown> = {};
	for (const key of Object.keys(value).sort()) {
		if (key === "cache_control") continue;
		const field = value[key];
		if (field === undefined) continue;
		sorted[key] = sortForDigest(field);
	}
	return sorted;
}

export function payloadDigest(payload: Payload): string {
	const top = { ...payload };
	for (const key of OUTPUT_LIMIT_KEYS) delete top[key];
	return createHash("sha256").update(JSON.stringify(sortForDigest(top))).digest("hex");
}

export function requestSnapshot(
	model: Model<Api>,
	thinkingLevel: string | undefined,
	payload: Payload,
	transcript: AgentMessage[],
	projected?: AgentMessage[],
): RequestSnapshot | undefined {
	if (model.api === "pi-virtual" || model.api === "claude-bridge" || !messageArrayKey(payload)) return undefined;
	const patch = projected ? transcriptPatch(projected, transcript) : undefined;
	const notice = checkpointNotice(payload, transcript);
	return {
		version: 1,
		provider: model.provider,
		model: model.id,
		thinkingLevel,
		hiddenTools: hiddenToolNames(payload, transcript),
		digest: payloadDigest(payload),
		...(patch ? { transcriptPatch: encodePatch(patch) } : {}),
		...(notice ? { checkpointNotice: notice } : {}),
	};
}

export function latestRequestSnapshot(entries: SessionEntry[]): SnapshotLocation | undefined {
	for (let index = entries.length - 1; index >= 0; index--) {
		const entry = entries[index];
		if (entry.type !== "custom" || entry.customType !== REQUEST_SNAPSHOT_TYPE) continue;
		const data = parseSnapshot(entry.data);
		if (!data) return undefined;
		for (let later = index + 1; later < entries.length; later++) {
			if (entries[later].type === "compaction") return undefined;
		}
		return { index, entry, data };
	}
	return undefined;
}

export function transcriptAtSnapshot(entries: SessionEntry[], index: number, patch?: string): AgentMessage[] | undefined {
	const projected = buildSessionProjection(entries.slice(0, index + 1)).messages;
	if (!patch) return projected;
	const delta = decodePatch(patch);
	if (!delta) return undefined;
	const changes = new Map(delta.changes.map((change) => [change.index, change]));
	const transcript: AgentMessage[] = [];
	for (let messageIndex = 0; messageIndex < delta.length; messageIndex++) {
		const change = changes.get(messageIndex);
		const message = change ? applyMessageChange(projected[messageIndex], change) : projected[messageIndex];
		if (!message) return undefined;
		transcript.push(message);
	}
	return transcript;
}

export async function restoreRequestFromSession(ctx: ExtensionContext, options: RestoreOptions = {}): Promise<RestoredRequest | { reason: string }> {
	const model = ctx.model;
	if (!model) return { reason: "no model is selected" };
	if (model.api === "pi-virtual") return { reason: "virtual model requests are not restored" };
	if (model.api === "claude-bridge") return { reason: "Claude bridge requests are not restored" };
	const entries = ctx.sessionManager.getBranch();
	const snapshot = latestRequestSnapshot(entries);
	if (!snapshot) return { reason: "the branch has no saved request" };
	if (model.provider !== snapshot.data.provider || model.id !== snapshot.data.model) {
		return { reason: "the selected model differs from the saved request" };
	}

	const transcript = transcriptAtSnapshot(entries, snapshot.index, snapshot.data.transcriptPatch);
	if (!transcript) return { reason: "the saved transcript is invalid" };
	const filtered = withCheckpointNotice(filterHiddenDeclarations(transcript, snapshot.data.hiddenTools), snapshot.data.checkpointNotice);
	const stop = new Error("pi-cached-compaction: dry run");
	const dryFetch = (() => Promise.reject(stop)) as unknown as typeof fetch;
	let built: Payload | undefined;
	try {
		await ctx.modelRegistry
			.streamSimple(model, { messages: convertToLlm(filtered) }, {
				reasoning: snapshot.data.thinkingLevel === "off" ? undefined : (snapshot.data.thinkingLevel as ThinkingLevel | undefined),
				sessionId: ctx.sessionManager.getSessionId(),
				...(options.thinkingBudgets ? { thinkingBudgets: options.thinkingBudgets } : {}),
				fetch: dryFetch,
				onPayload: (params: unknown) => {
					if (isPlainObject(params)) built = params;
					throw stop;
				},
			})
			.result();
	} catch (error) {
		if (!built) {
			return { reason: `the provider request could not be rebuilt: ${error instanceof Error ? error.message : String(error)}` };
		}
	}
	if (!built) return { reason: "the provider did not build a request" };

	const payload = options.preparePayload ? options.preparePayload(built) : built;
	if (payloadDigest(payload) !== snapshot.data.digest) {
		return { reason: "the request rebuilt from the session differs from the saved request" };
	}
	return {
		transcript,
		payload,
		thinkingLevel: snapshot.data.thinkingLevel,
		model,
		at: Date.parse(snapshot.entry.timestamp) || Date.now(),
	};
}
