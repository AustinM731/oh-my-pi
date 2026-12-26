import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { removeWithRetries } from "@oh-my-pi/pi-utils";
import { expect, it } from "bun:test";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { parseComposerPrediction } from "@oh-my-pi/pi-coding-agent/modes/controllers/composer-prediction-controller";
import {
	buildRemotePredictionMessages,
	MAX_REMOTE_PREDICTION_BYTES,
} from "@oh-my-pi/pi-coding-agent/modes/prediction-endpoint";
import { RpcClient } from "@oh-my-pi/pi-coding-agent/modes/rpc/rpc-client";
import { RpcNextMessagePredictor } from "@oh-my-pi/pi-coding-agent/modes/rpc/rpc-next-message-prediction";
import type { RpcNextMessagePredictionFrame } from "@oh-my-pi/pi-coding-agent/modes/rpc/rpc-types";
import { SecretObfuscator } from "@oh-my-pi/pi-coding-agent/secrets/obfuscator";
import type { AgentSession } from "@oh-my-pi/pi-coding-agent/session/agent-session";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";

const token = "test-token";

async function withClient(url: URL, run: (client: RpcClient) => Promise<void>, providerKey?: string) {
	const directory = await fs.mkdtemp(path.join(os.tmpdir(), "omp-prediction-http-"));
	const client = new RpcClient({
		command: [process.execPath, path.join(import.meta.dir, "fixtures", "prediction-rpc-agent.ts")],
		cwd: directory,
		predictionEndpoint: { url: new URL("/v1/predictions", url).href, token, providerKey },
		env: {
			PI_CODING_AGENT_DIR: directory,
			PI_NO_TITLE: "1",

			NO_PROXY: "127.0.0.1,localhost",
			no_proxy: "127.0.0.1,localhost",
		},
	});
	try {
		await client.start();
		await run(client);
	} finally {
		await client.stop();
		await removeWithRetries(directory);
	}
}

it("fails closed on invalid responses, distinguishes timeouts and recovers on the next request", async () => {
	const cases = [
		[new Response(null, { status: 401 }), "error"],
		[Response.redirect("http://127.0.0.1:1/"), "error"],
		[new Response(null, { status: 504 }), "timeout"],
		[new Response("not json"), "error"],
		[Response.json({ status: "offered", choices: ["one", "two"] }), "error"],
		[Response.json({ status: "offered", choices: ["bad\nchoice"] }), "error"],
		[Response.json({ status: "offered", choices: [] }), "error"],
		[Response.json({ status: "skipped", choices: [] }), "skipped"],
		[Response.json({ status: "offered", choices: ["try again"] }), "offered"],
	] as const;
	let count = 0;
	using server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => cases[count++][0] });
	await withClient(server.url, async client => {
		for (const [, status] of cases) {
			const frame = Promise.withResolvers<RpcNextMessagePredictionFrame>();
			const unsubscribe = client.onNextMessagePrediction(frame.resolve);
			const id = await client.predictNextMessage();
			expect(await frame.promise).toMatchObject({ predictionId: id, status });
			unsubscribe();
		}
		expect(count).toBe(cases.length);
	});
});

it("delegates only inference over HTTP and keeps session invalidation on the agent", async () => {
	const requests: unknown[] = [];
	using server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request) {
			requests.push([
				request.method,
				new URL(request.url).pathname,
				request.headers.get("authorization"),
				request.headers.get("X-Preempt-Provider-Key"),
				await request.json(),
			]);
			return Response.json({ status: "offered", choices: ["review these edits"] });
		},
	});
	await withClient(
		server.url,
		async client => {
			const offered = Promise.withResolvers<RpcNextMessagePredictionFrame>();
			const retired = Promise.withResolvers<RpcNextMessagePredictionFrame>();
			client.onNextMessagePrediction(frame =>
				frame.status !== "retired" ? offered.resolve(frame) : retired.resolve(frame),
			);
			const id = await client.predictNextMessage();
			expect(await offered.promise).toMatchObject({ predictionId: id, choices: ["review these edits"] });
			expect(requests).toEqual([
				[
					"POST",
					"/v1/predictions",
					"Bearer " + token,
					"test-provider",
					{
						messages: [{ role: "user", content: "review these edits" }],
						maxChoices: 1,
						retain: false,
					},
				],
			]);
			await client.bash("printf done");
			expect(await retired.promise).toMatchObject({ predictionId: id, status: "retired" });
		},
		"test-provider",
	);
});

it("rejects unsafe prediction settings before launching the agent", async () => {
	const endpoint = { url: "https://example.com/v1/predictions", token };
	const command = () => {
		throw new Error("unexpected launch");
	};
	for (const url of [
		"",
		"http://example.com",
		"https://user:pass@example.com",
		"https://example.com/?token=secret",
		"invalid",
	]) {
		await expect(new RpcClient({ command, predictionEndpoint: { ...endpoint, url } }).start()).rejects.toThrow(
			/prediction endpoint/i,
		);
	}
	await expect(new RpcClient({ command, predictionEndpoint: { ...endpoint, token: " " } }).start()).rejects.toThrow(
		"token",
	);
	await expect(
		new RpcClient({ command, predictionEndpoint: endpoint, args: ["--prediction-endpoint", endpoint.url] }).start(),
	).rejects.toThrow("only once");
	await expect(new RpcClient({ spawn: command, predictionEndpoint: endpoint }).start()).rejects.toThrow(
		"custom RPC transport",
	);
});

it("projects settled text, coalesces same-role turns, bounds long histories and unwraps nested quotes", () => {
	expect(parseComposerPrediction('"`bun check`"')).toBe("bun check");
	expect(parseComposerPrediction("`bun check`")).toBe("bun check");

	const projected = buildRemotePredictionMessages([
		{ role: "user", content: "inspect build", timestamp: 1 },
		{
			role: "assistant",
			stopReason: "toolUse",
			content: [
				{ type: "thinking", thinking: "secret reasoning" },
				{ type: "text", text: "Checking logs." },
				{ type: "toolCall", id: "t1", name: "bash", arguments: {} },
			],
		} as never,
		{ role: "toolResult", toolCallId: "t1", toolName: "bash", content: "private output" } as never,
		{
			role: "assistant",
			stopReason: "aborted",
			content: [{ type: "text", text: "interrupted partial" }],
		} as never,
		{
			role: "assistant",
			stopReason: "stop",
			content: [{ type: "text", text: "All tests pass." }],
		} as never,
	]);
	expect(projected).toEqual([
		{ role: "user", content: "inspect build" },
		{ role: "assistant", content: "Checking logs.\n\nAll tests pass." },
	]);

	const manyTurns = Array.from({ length: 600 }, (_, i) => ({
		role: (i % 2 === 0 ? "user" : "assistant") as "user" | "assistant",
		stopReason: "stop",
		content: [{ type: "text", text: `msg-${i}` }],
		timestamp: i,
	}));
	const cappedCount = buildRemotePredictionMessages(manyTurns as never);
	expect(cappedCount).toHaveLength(512);
	expect(cappedCount.at(-1)?.content).toBe("msg-599");

	const oversized = buildRemotePredictionMessages([
		{ role: "user", content: "x".repeat(300_000) + "-end", timestamp: 1 },
	] as never);
	expect(oversized).toHaveLength(1);
	expect(oversized[0]!.content.endsWith("-end")).toBe(true);
	expect(Buffer.byteLength(JSON.stringify(oversized))).toBeLessThanOrEqual(200 * 1024);
});

it("treats an empty PI_PREDICTION_PROVIDER_KEY as unset and rejects invalid direct CLI endpoints at startup", async () => {
	const directory = await fs.mkdtemp(path.join(os.tmpdir(), "omp-prediction-cli-"));
	const fixture = path.join(import.meta.dir, "fixtures", "prediction-rpc-agent.ts");
	let seenProviderKey: string | null = "uncalled";
	using server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		fetch(request) {
			seenProviderKey = request.headers.get("X-Preempt-Provider-Key");
			return Response.json({ status: "offered", choices: ['"`ship it`"'] });
		},
	});
	try {
		const badClient = new RpcClient({
			command: [process.execPath, fixture],
			cwd: directory,
			args: ["--prediction-endpoint", "http://example.com/v1/predictions"],
			env: {
				PI_CODING_AGENT_DIR: directory,
				PI_NO_TITLE: "1",
				PI_PREDICTION_TOKEN: token,
			},
		});
		await expect(badClient.start()).rejects.toThrow(/secure transport|HTTPS/i);

		const emptyClient = new RpcClient({
			command: [process.execPath, fixture],
			cwd: directory,
			args: ["--prediction-endpoint", ""],
			env: {
				PI_CODING_AGENT_DIR: directory,
				PI_NO_TITLE: "1",
				PI_PREDICTION_TOKEN: token,
			},
		});
		await expect(emptyClient.start()).rejects.toThrow(/Invalid prediction endpoint URL/i);

		const client = new RpcClient({
			command: [process.execPath, fixture],
			cwd: directory,
			args: ["--prediction-endpoint", new URL("/v1/predictions", server.url).href],
			env: {
				PI_CODING_AGENT_DIR: directory,
				PI_NO_TITLE: "1",
				PI_PREDICTION_TOKEN: token,
				PI_PREDICTION_PROVIDER_KEY: "",
				NO_PROXY: "127.0.0.1,localhost",
				no_proxy: "127.0.0.1,localhost",
			},
		});
		try {
			await client.start();
			const frame = Promise.withResolvers<RpcNextMessagePredictionFrame>();
			client.onNextMessagePrediction(frame.resolve);
			const id = await client.predictNextMessage();
			// Server returning unnormalized nested quotes is rejected fail-closed by the client.
			expect(await frame.promise).toMatchObject({ predictionId: id, status: "error" });
			expect(seenProviderKey).toBeNull();
		} finally {
			await client.stop();
		}
	} finally {
		await removeWithRetries(directory);
	}
});

it("aborts a pending HTTP prediction on cancel, emits no late offer, and recovers on the next request", async () => {
	let requestCount = 0;
	let firstAborted = false;
	const firstStarted = Promise.withResolvers<void>();
	const firstDone = Promise.withResolvers<void>();
	using server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request) {
			requestCount++;
			if (requestCount === 1) {
				const abortWait = Promise.withResolvers<void>();
				if (request.signal.aborted) {
					firstAborted = true;
					abortWait.resolve();
				} else {
					request.signal.addEventListener(
						"abort",
						() => {
							firstAborted = true;
							abortWait.resolve();
						},
						{ once: true },
					);
				}
				firstStarted.resolve();
				await abortWait.promise;
				await Bun.sleep(20);
				firstDone.resolve();
				return Response.json({ status: "offered", choices: ["late offer"] });
			}
			return Response.json({ status: "offered", choices: ["recovered after cancel"] });
		},
	});
	await withClient(server.url, async client => {
		const frames: RpcNextMessagePredictionFrame[] = [];
		const cancelled = Promise.withResolvers<RpcNextMessagePredictionFrame>();
		const recovered = Promise.withResolvers<RpcNextMessagePredictionFrame>();
		client.onNextMessagePrediction(frame => {
			frames.push(frame);
			if (frame.status === "cancelled") cancelled.resolve(frame);
			if (frame.status === "offered") recovered.resolve(frame);
		});

		const firstId = await client.predictNextMessage();
		await firstStarted.promise;
		expect(await client.cancelNextMessagePrediction(firstId)).toBe(true);
		expect(await cancelled.promise).toMatchObject({ predictionId: firstId, status: "cancelled" });
		await firstDone.promise;
		await Bun.sleep(20);

		expect(firstAborted).toBe(true);
		expect(frames).toEqual([{ type: "next_message_prediction", predictionId: firstId, status: "cancelled" }]);

		const secondId = await client.predictNextMessage();
		expect(await recovered.promise).toMatchObject({
			predictionId: secondId,
			status: "offered",
			choices: ["recovered after cancel"],
		});
		expect(frames).toEqual([
			{ type: "next_message_prediction", predictionId: firstId, status: "cancelled" },
			{
				type: "next_message_prediction",
				predictionId: secondId,
				status: "offered",
				choices: ["recovered after cancel"],
			},
		]);
		expect(requestCount).toBe(2);
	});
});

it("aborts a pending HTTP prediction on client deadline timeout, emits no late offer, and recovers", async () => {
	let requestCount = 0;
	let firstAborted = false;
	const firstDone = Promise.withResolvers<void>();
	using server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request) {
			requestCount++;
			if (requestCount === 1) {
				const abortWait = Promise.withResolvers<void>();
				if (request.signal.aborted) {
					firstAborted = true;
					abortWait.resolve();
				} else {
					request.signal.addEventListener(
						"abort",
						() => {
							firstAborted = true;
							abortWait.resolve();
						},
						{ once: true },
					);
				}
				await abortWait.promise;
				await Bun.sleep(20);
				firstDone.resolve();
				return Response.json({ status: "offered", choices: ["late offer"] });
			}
			return Response.json({ status: "offered", choices: ["recovered after timeout"] });
		},
	});
	const session = {
		model: undefined,
		isStreaming: false,
		isBashRunning: false,
		hasAdmittedSubmission: false,
		queuedMessageCount: 0,
		isSessionTransitioning: false,
		isCompacting: false,
		isGeneratingHandoff: false,
		messages: [{ role: "user", content: "check timeout", timestamp: 1 }],
		sessionManager: SessionManager.inMemory(),
		settings: Settings.isolated({
			"composer.predictions": true,
			"composer.predictionAlternatives": false,
		}),
	} as unknown as AgentSession;
	const frames: RpcNextMessagePredictionFrame[] = [];
	const timedOut = Promise.withResolvers<RpcNextMessagePredictionFrame>();
	const recovered = Promise.withResolvers<RpcNextMessagePredictionFrame>();
	const predictor = new RpcNextMessagePredictor(
		session,
		frame => {
			frames.push(frame);
			if (frame.status === "timeout") timedOut.resolve(frame);
			if (frame.status === "offered") recovered.resolve(frame);
		},
		{
			endpoint: { url: new URL("/v1/predictions", server.url).href, token },
			deadlineMs: 50,
		},
	);

	const firstId = predictor.request();
	expect(firstId).not.toBeNull();
	expect(await timedOut.promise).toMatchObject({ predictionId: firstId, status: "timeout" });
	await firstDone.promise;
	await Bun.sleep(30);

	expect(firstAborted).toBe(true);
	expect(frames).toEqual([{ type: "next_message_prediction", predictionId: firstId, status: "timeout" }]);

	const secondId = predictor.request();
	expect(secondId).not.toBeNull();
	expect(await recovered.promise).toMatchObject({
		predictionId: secondId,
		status: "offered",
		choices: ["recovered after timeout"],
	});
	expect(frames).toEqual([
		{ type: "next_message_prediction", predictionId: firstId, status: "timeout" },
		{
			type: "next_message_prediction",
			predictionId: secondId,
			status: "offered",
			choices: ["recovered after timeout"],
		},
	]);
	expect(requestCount).toBe(2);
});

it("obfuscates secrets before projecting or bounding outbound prediction requests and restores placeholders in offered choices", async () => {
	const secret = "synthetic-prediction-secret-9876543210";
	const obfuscator = new SecretObfuscator(
		[{ type: "plain", content: secret, mode: "obfuscate", friendlyName: "PREDICTION_SECRET" }],
		"prediction-test-placeholder-key",
	);

	const oversizedObfuscated = buildRemotePredictionMessages(
		[{ role: "user", content: `${"x".repeat(MAX_REMOTE_PREDICTION_BYTES)} ${secret}`, timestamp: 1 }],
		MAX_REMOTE_PREDICTION_BYTES,
		obfuscator,
	);
	expect(JSON.stringify(oversizedObfuscated)).not.toContain(secret);
	expect(Buffer.byteLength(JSON.stringify(oversizedObfuscated))).toBeLessThanOrEqual(MAX_REMOTE_PREDICTION_BYTES);

	const receivedBodies: { messages: { role: string; content: string }[] }[] = [];
	using server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request) {
			const body = (await request.json()) as { messages: { role: string; content: string }[] };
			receivedBodies.push(body);
			if (receivedBodies.length === 1) {
				const placeholder = /\$\$[^\s$]+\$\$/.exec(body.messages[0]!.content)![0];
				return Response.json({ status: "offered", choices: [`verify ${placeholder} works`] });
			}
			return Response.json({ status: "offered", choices: ["continue"] });
		},
	});
	const messages = [
		{ role: "user" as const, content: `rotate ${secret}`, timestamp: 1 },
		{
			role: "assistant" as const,
			stopReason: "stop" as const,
			content: [{ type: "text" as const, text: `Validated ${secret}.` }],
		},
	];
	const session = {
		model: undefined,
		obfuscator,
		isStreaming: false,
		isBashRunning: false,
		hasAdmittedSubmission: false,
		queuedMessageCount: 0,
		isSessionTransitioning: false,
		isCompacting: false,
		isGeneratingHandoff: false,
		messages,
		sessionManager: SessionManager.inMemory(),
		settings: Settings.isolated({
			"composer.predictions": true,
			"composer.predictionAlternatives": false,
		}),
	} as unknown as AgentSession;
	const firstOffer = Promise.withResolvers<RpcNextMessagePredictionFrame>();
	const secondOffer = Promise.withResolvers<RpcNextMessagePredictionFrame>();
	let seenFrames = 0;
	const predictor = new RpcNextMessagePredictor(
		session,
		frame => {
			seenFrames++;
			if (seenFrames === 1) firstOffer.resolve(frame);
			else secondOffer.resolve(frame);
		},
		{ endpoint: { url: new URL("/v1/predictions", server.url).href, token } },
	);

	const firstId = predictor.request();
	expect(firstId).not.toBeNull();
	expect(await firstOffer.promise).toMatchObject({
		predictionId: firstId,
		status: "offered",
		choices: [`verify ${secret} works`],
	});
	expect(JSON.stringify(receivedBodies[0])).not.toContain(secret);

	obfuscator.setObfuscating(false);
	messages.push({ role: "user", content: `plain ${secret}`, timestamp: 2 });
	const secondId = predictor.request();
	expect(secondId).not.toBeNull();
	expect(await secondOffer.promise).toMatchObject({
		predictionId: secondId,
		status: "offered",
		choices: ["continue"],
	});
	expect(JSON.stringify(receivedBodies[1])).toContain(secret);
});
