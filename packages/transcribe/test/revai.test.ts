import { createServer } from "node:http";
import { rm } from "node:fs/promises";
import type { AddressInfo } from "node:net";
import { dirname } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { transcribe } from "../src/index.js";
import { ProviderError } from "../src/providers/http.js";
import { transcribeRevAI } from "../src/providers/revai.js";
import { audioInput as makeAudioInput, fakeServer, formData, json, type FakeServer } from "./helpers.js";

const KEY = "fake-revai-key-SECRET";
const PRIVATE_TEXT = "private transcript words";
let server: FakeServer | null = null;
const tempDirs: string[] = [];
async function audioInput(seconds: number) {
  const input = await makeAudioInput(seconds);
  tempDirs.push(dirname(input.wavPath));
  return input;
}
afterEach(async () => {
  await server?.close();
  server = null;
  await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

const transcript = {
  monologues: [{ speaker: 0, elements: [
    { type: "text", value: "Hello", ts: 0.25, end_ts: 0.6 },
    { type: "punct", value: "," },
    { type: "punct", value: " " },
    { type: "text", value: "world", ts: 0.7, end_ts: 1.2 },
    { type: "punct", value: "." },
  ] }],
};

describe("revai", () => {
  it("uploads a multipart WAV, polls the same job, and retrieves timestamped JSON", async () => {
    let polls = 0;
    server = await fakeServer((req, res) => {
      if (req.method === "POST") return json(res, { id: "j1", status: "in_progress" }, 201);
      if (req.url.endsWith("/transcript")) return json(res, transcript);
      return json(res, { id: "j1", status: ++polls === 1 ? "in_progress" : "transcribed", language: "en" });
    });
    const input = await audioInput(3);
    const result = await transcribeRevAI(input, { apiKey: KEY, baseUrl: `${server.url}/speechtotext/v1/` }, { pollIntervalMs: 1 });
    expect(result).toEqual({
      segments: [{ startMs: 250, endMs: 1200, text: "Hello, world." }],
      engine: "revai:machine", language: "en", gaps: [],
    });
    expect(server.requests.map(({ method, url }) => `${method} ${url}`)).toEqual([
      "POST /speechtotext/v1/jobs", "GET /speechtotext/v1/jobs/j1", "GET /speechtotext/v1/jobs/j1",
      "GET /speechtotext/v1/jobs/j1/transcript",
    ]);
    for (const request of server.requests) expect(request.headers.authorization).toBe(`Bearer ${KEY}`);
    expect(server.requests.at(-1)?.headers.accept).toBe("application/vnd.rev.transcript.v1.0+json");
    const form = await formData(server.requests[0]);
    expect(JSON.parse(String(form.get("options")))).toEqual({ transcriber: "machine" });
    const media = form.get("media") as File;
    expect(media.name).toBe("audio.wav");
    expect(media.type).toBe("audio/wav");
    expect(media.size).toBe(44 + 3 * 32000);
    expect(Buffer.from(await media.arrayBuffer()).subarray(0, 4).toString()).toBe("RIFF");
    expect(input.progress[0]).toBe(0.2);
    expect(input.progress.at(-1)).toBe(1);
    expect(input.progress.every((p, i, list) => p >= 0 && p <= 1 && (i === 0 || p >= list[i - 1]))).toBe(true);
  });

  it("dispatches through the public transcribe API from a WAV", async () => {
    server = await fakeServer((req, res) => json(res, req.method === "POST" ? { id: "done", status: "transcribed" } : transcript));
    const input = await audioInput(3);
    const result = await transcribe(input.wavPath, { kind: "revai", apiKey: KEY, baseUrl: server.url });
    expect(result.engine).toBe("revai:machine");
    expect(result.segments).toEqual([{ startMs: 250, endMs: 1200, text: "Hello, world." }]);
  });

  it("keeps speaker turns separate, sorts them, and clamps times to the recording", async () => {
    server = await fakeServer((req, res) => json(res, req.method === "POST" ? { id: "done", status: "transcribed" } : {
      monologues: [
        { elements: [{ type: "text", value: "Last", ts: 2, end_ts: 9 }] },
        { elements: [{ type: "text", value: "First", ts: -0.2, end_ts: 1 }] },
        { elements: [{ type: "text", value: "Outside", ts: 10, end_ts: 11 }] },
        { elements: [{ type: "text", value: "Backwards", ts: 2, end_ts: 1 }] },
      ],
    }));
    const result = await transcribeRevAI(await audioInput(3), { apiKey: KEY, baseUrl: server.url, model: "machine" });
    expect(result.segments).toEqual([
      { startMs: 0, endMs: 1000, text: "First" }, { startMs: 2000, endMs: 3000, text: "Last" },
    ]);
  });

  it("returns no segments for audio without recognized words", async () => {
    server = await fakeServer((req, res) => json(res, req.method === "POST" ? { id: "done", status: "transcribed" } : {
      monologues: [{ elements: [{ type: "unknown", value: "[noise]" }, { type: "punct", value: " " }] }, { elements: [] }],
    }));
    expect((await transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url })).segments).toEqual([]);
  });

  it.each(["upload", "poll", "transcript"])("reports %s HTTP errors without exposing response data", async (stage) => {
    server = await fakeServer((req, res) => {
      const current = req.method === "POST" ? "upload" : req.url.endsWith("/transcript") ? "transcript" : "poll";
      if (stage === current) return json(res, { detail: `${KEY} ${PRIVATE_TEXT}` }, 401);
      return json(res, { id: "j1", status: stage === "poll" ? "in_progress" : "transcribed" });
    });
    const error = await transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }, { pollIntervalMs: 1 }).catch((e: Error) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(error).toMatchObject({ provider: "revai", status: 401 });
    expect(String(error)).toContain("check the API key");
    expect(String(error)).not.toContain(KEY);
    expect(String(error)).not.toContain(PRIVATE_TEXT);
  });

  it("handles a failed job without quoting the provider's failure detail", async () => {
    server = await fakeServer((_req, res) => json(res, { id: "j1", status: "failed", failure_detail: `${KEY} ${PRIVATE_TEXT}` }));
    const error = await transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }).catch((e: Error) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(String(error)).toContain("the provider reported an error");
    expect(String(error)).not.toContain(KEY);
    expect(String(error)).not.toContain(PRIVATE_TEXT);
    expect(server.requests).toHaveLength(1);
  });

  it.each([
    { id: "", status: "in_progress" }, { id: "j1", status: "surprise" }, { status: "transcribed" },
  ])("rejects malformed job responses: %j", async (body) => {
    server = await fakeServer((_req, res) => json(res, { ...body, detail: PRIVATE_TEXT }));
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }))
      .rejects.toThrow("unexpected job answer shape");
    expect(server.requests).toHaveLength(1);
  });

  it("rejects a poll response for a different job without following its ID", async () => {
    server = await fakeServer((req, res) => json(res, { id: req.method === "POST" ? "j1" : "other", status: "in_progress" }));
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }, { pollIntervalMs: 1 }))
      .rejects.toThrow("unexpected job answer shape");
    expect(server.requests).toHaveLength(2);
  });

  it("rejects transcript text without timestamps instead of inventing times", async () => {
    server = await fakeServer((req, res) => json(res, req.method === "POST" ? { id: "j1", status: "transcribed" } : {
      monologues: [{ elements: [{ type: "text", value: PRIVATE_TEXT }] }],
    }));
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }))
      .rejects.toThrow("unexpected transcript answer shape");
  });

  it("encodes the submitted job ID in every subsequent URL", async () => {
    server = await fakeServer((req, res) => json(res, req.method === "POST" ? { id: "job/with?chars", status: "transcribed" } : { monologues: [] }));
    await transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url });
    expect(server.requests[1].url).toBe("/jobs/job%2Fwith%3Fchars/transcript");
  });

  it("honours cancellation before reading or uploading any audio", async () => {
    const controller = new AbortController();
    controller.abort();
    const input = await audioInput(1);
    input.wavPath = "this-file-does-not-exist.wav";
    await expect(transcribeRevAI({ ...input, signal: controller.signal }, { apiKey: KEY }))
      .rejects.toMatchObject({ name: "AbortError" });
  });

  it("cancels a pending upload without sending another request", async () => {
    const controller = new AbortController();
    let received = false;
    const uploadServer = createServer((req) => {
      req.once("data", () => { received = true; controller.abort(); });
    });
    await new Promise<void>((resolve) => uploadServer.listen(0, "127.0.0.1", resolve));
    const { port } = uploadServer.address() as AddressInfo;
    try {
      await expect(transcribeRevAI({ ...await audioInput(3), signal: controller.signal }, {
        apiKey: KEY, baseUrl: `http://127.0.0.1:${port}`,
      })).rejects.toMatchObject({ name: "AbortError" });
      expect(received).toBe(true);
    } finally {
      uploadServer.closeAllConnections();
      await new Promise<void>((resolve) => uploadServer.close(() => resolve()));
    }
  });

  it("cancels during a polling wait without making another request", async () => {
    const controller = new AbortController();
    server = await fakeServer((_req, res) => json(res, { id: "j1", status: "in_progress" }));
    const input = await audioInput(1);
    await expect(transcribeRevAI({
      ...input, signal: controller.signal, onProgress: () => controller.abort(),
    }, { apiKey: KEY, baseUrl: server.url }, { pollIntervalMs: 60_000 }))
      .rejects.toMatchObject({ name: "AbortError" });
    expect(server.requests).toHaveLength(1);
  });

  it.each(["poll", "transcript"])("cancels an in-flight %s request", async (stage) => {
    const controller = new AbortController();
    server = await fakeServer((req, res) => {
      if (req.method === "POST") return json(res, { id: "j1", status: stage === "poll" ? "in_progress" : "transcribed" });
      controller.abort();
      json(res, {});
    });
    await expect(transcribeRevAI({ ...await audioInput(1), signal: controller.signal }, {
      apiKey: KEY, baseUrl: server.url,
    }, { pollIntervalMs: 1 })).rejects.toMatchObject({ name: "AbortError" });
    expect(server.requests).toHaveLength(2);
  });

  it("bounds polling time even when the poll interval exceeds the timeout", async () => {
    server = await fakeServer((_req, res) => json(res, { id: "j1", status: "in_progress" }));
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }, {
      pollIntervalMs: 60_000, timeoutMs: 20,
    })).rejects.toThrow("timed out waiting for the transcript");
    expect(server.requests).toHaveLength(1);
  });

  it.each(["poll", "transcript"])("times out a stalled %s response", async (stage) => {
    server = await fakeServer((req, res) => {
      if (req.method === "POST") return json(res, { id: "j1", status: stage === "poll" ? "in_progress" : "transcribed" });
      // Headers arrive, but the body never completes; the overall deadline still applies.
      res.writeHead(200, { "content-type": "application/json" });
      res.write("{");
    });
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url }, {
      pollIntervalMs: 1, timeoutMs: 100,
    })).rejects.toThrow("timed out waiting for the transcript");
    expect(server.requests).toHaveLength(2);
  });

  it("refuses unsupported models before uploading audio", async () => {
    server = await fakeServer((_req, res) => json(res, {}));
    await expect(transcribeRevAI(await audioInput(1), { apiKey: KEY, baseUrl: server.url, model: "human" }))
      .rejects.toThrow("the only supported model is machine");
    expect(server.requests).toEqual([]);
  });
});
