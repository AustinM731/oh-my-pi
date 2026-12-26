import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { SecretObfuscator } from "../secrets/obfuscator";
import { SecretValueSet } from "../secrets/placeholder";
import { isUserQueuedMessage, queueChipText } from "../session/queued-messages";

export interface PredictionEndpoint {
	/** Full POST URL, including /v1/predictions. */
	url: string;
	token: string;
	/** Explicit model credential for servers that accept relay. */
	providerKey?: string;
}

export interface RemotePredictionMessage {
	role: "user" | "assistant";
	content: string;
}

export const MAX_REMOTE_PREDICTION_MESSAGES = 512;
export const MAX_REMOTE_PREDICTION_BYTES = 200 * 1024;

/** Validate before passing a URL to a launcher or sending any conversation text. */
export function predictionURL(endpoint: PredictionEndpoint): URL {
	let url: URL;
	try {
		url = new URL(endpoint.url);
	} catch {
		throw new Error("Invalid prediction endpoint URL");
	}
	const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
	if (
		url.search ||
		url.hash ||
		url.username ||
		url.password ||
		!(url.protocol === "https:" || (local && url.protocol === "http:"))
	)
		throw new Error("Prediction endpoint requires HTTPS outside loopback and no URL credentials, query or fragment");
	if (!endpoint.token?.trim() || /[\r\n]/.test(endpoint.token))
		throw new Error("Prediction endpoint requires a token");
	if (
		endpoint.providerKey !== undefined &&
		(!/^[!-~]{1,4096}$/.test(endpoint.providerKey) || endpoint.providerKey.includes(","))
	)
		throw new Error("Invalid prediction provider key");
	return url;
}

function extractMessageText(message: AgentMessage): RemotePredictionMessage | undefined {
	if (message.role === "assistant") {
		if (message.stopReason === "aborted" || message.stopReason === "error") return undefined;
		const content = message.content.flatMap(block => (block.type === "text" ? [block.text] : [])).join("\n");
		return content ? { role: "assistant", content } : undefined;
	}
	if (message.role === "user") {
		const content =
			typeof message.content === "string"
				? message.content
				: message.content.flatMap(block => (block.type === "text" ? [block.text] : [])).join("\n");
		return content ? { role: "user", content } : undefined;
	}
	if (message.role === "custom" && isUserQueuedMessage(message)) {
		const content = queueChipText(message);
		return content ? { role: "user", content } : undefined;
	}
	return undefined;
}

/**
 * Project settled user and assistant text for an external prediction service, coalescing adjacent
 * same-role fragments (from intermediate tool turns) and bounding the tail to Preempt's limits.
 */
export function buildRemotePredictionMessages(
	messages: readonly AgentMessage[],
	maxBytes = MAX_REMOTE_PREDICTION_BYTES,
	obfuscator?: SecretObfuscator,
): RemotePredictionMessage[] {
	const extracted: RemotePredictionMessage[] = [];
	for (const message of messages) {
		const entry = extractMessageText(message);
		if (entry) extracted.push(entry);
	}
	const sanitized =
		obfuscator?.obfuscates() && extracted.length > 0
			? obfuscator.batch(() => {
					const sharedRegexSecretValues = new SecretValueSet();
					for (const entry of extracted) {
						for (const value of obfuscator.collectRegexSecretValuesForObfuscation(entry.content)) {
							sharedRegexSecretValues.add(value);
						}
					}
					return extracted.map(({ role, content }) => ({
						role,
						content:
							role === "assistant"
								? obfuscator.stripUnsafeFriendlyPlaceholderPrefixes(
										obfuscator.obfuscate(content, sharedRegexSecretValues),
										sharedRegexSecretValues,
									)
								: obfuscator.obfuscate(content, sharedRegexSecretValues),
					}));
				})
			: extracted;
	const coalesced: RemotePredictionMessage[] = [];
	for (const { role, content } of sanitized) {
		if (!content) continue;
		const previous = coalesced.at(-1);
		if (previous?.role === role) {
			previous.content = `${previous.content}\n\n${content}`;
		} else {
			coalesced.push({ role, content });
		}
	}
	const encoder = new TextEncoder();
	const kept: RemotePredictionMessage[] = [];
	let used = 2;
	for (let i = coalesced.length - 1; i >= 0 && kept.length < MAX_REMOTE_PREDICTION_MESSAGES; i--) {
		const { role, content } = coalesced[i]!;
		const entryBytes = encoder.encode(JSON.stringify({ role, content })).byteLength + (kept.length ? 1 : 0);
		if (used + entryBytes <= maxBytes) {
			kept.push({ role, content });
			used += entryBytes;
			continue;
		}
		if (kept.length === 0) {
			let slice = content.slice(-Math.max(1, Math.floor(maxBytes / 2))).toWellFormed();
			while (slice && encoder.encode(JSON.stringify({ role, content: slice })).byteLength + 2 > maxBytes) {
				slice = slice.slice(Math.max(1, Math.ceil(slice.length / 4))).toWellFormed();
			}
			if (slice) kept.push({ role, content: slice });
		}
		break;
	}
	return kept.reverse();
}
