import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { removeWithRetries } from "@oh-my-pi/pi-utils";
import { expect, it } from "bun:test";
import { RpcClient } from "@oh-my-pi/pi-coding-agent/modes/rpc/rpc-client";
import type { RpcNextMessagePredictionFrame } from "@oh-my-pi/pi-coding-agent/modes/rpc/rpc-types";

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

it("projects settled text, coalesces same-role turns, bounds long histories and unwraps nested quotes", async () => {
	const { buildRemotePredictionMessages } = await import("@oh-my-pi/pi-coding-agent/modes/prediction-endpoint");
	const { parseComposerPrediction } =
		await import("@oh-my-pi/pi-coding-agent/modes/controllers/composer-prediction-controller");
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
