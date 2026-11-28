/** Rev.ai asynchronous speech-to-text: upload a WAV, poll, then fetch timed words. */
import { readFile } from "node:fs/promises";
import { z } from "zod";
import { throwIfAborted } from "../audio.js";
import { groupWordsIntoSegments, toTimeline, type TimedWord } from "../chunking.js";
import type { AudioInput, EngineOutput } from "./common.js";
import { joinUrl, ProviderError, requestJson, sleep } from "./http.js";

export const REVAI_BASE_URL = "https://api.rev.ai/speechtotext/v1";

const Job = z.object({
  id: z.string().min(1),
  status: z.enum(["in_progress", "transcribed", "failed"]),
  language: z.string().nullish(),
});

const Transcript = z.object({
  monologues: z.array(z.object({
    elements: z.array(z.discriminatedUnion("type", [
      z.object({ type: z.literal("text"), value: z.string(), ts: z.number(), end_ts: z.number() }),
      z.object({ type: z.enum(["punct", "unknown"]), value: z.string() }),
    ])),
  })),
});

export interface RevAILimits {
  pollIntervalMs?: number;
  /** Maximum time after submission, including polling and transcript retrieval. */
  timeoutMs?: number;
}

export async function transcribeRevAI(
  input: AudioInput,
  config: { apiKey: string; model?: string; baseUrl?: string },
  limits: RevAILimits = {},
): Promise<EngineOutput> {
  const provider = "revai";
  throwIfAborted(input.signal);
  // Never turn a model name into a request for Rev.ai's human transcription service.
  if (config.model !== undefined && config.model !== "machine") {
    throw new ProviderError(provider, undefined, "the only supported model is machine");
  }
  const base = config.baseUrl || REVAI_BASE_URL;
  const auth = { Authorization: `Bearer ${config.apiKey}` };
  const audio = await readFile(input.wavPath, { signal: input.signal });
  throwIfAborted(input.signal);
  const form = new FormData();
  form.append("media", new Blob([new Uint8Array(audio)], { type: "audio/wav" }), "audio.wav");
  form.append("options", JSON.stringify({ transcriber: "machine" }));
  const created = Job.safeParse(await requestJson(provider, joinUrl(base, "jobs"), {
    method: "POST", headers: auth, body: form,
  }, input.signal));
  if (!created.success) throw new ProviderError(provider, 200, "unexpected job answer shape");
  input.onProgress?.(0.2);

  const deadline = new AbortController();
  const timer = setTimeout(() => deadline.abort(), limits.timeoutMs ?? 60 * 60 * 1000);
  const signal = input.signal ? AbortSignal.any([input.signal, deadline.signal]) : deadline.signal;
  const jobUrl = joinUrl(base, `jobs/${encodeURIComponent(created.data.id)}`);
  const started = Date.now();
  try {
    let job = created.data;
    while (job.status !== "transcribed") {
      if (job.status === "failed") throw new ProviderError(provider, undefined, "the provider reported an error for this audio");
      await sleep(limits.pollIntervalMs ?? 3000, signal);
      const next = Job.safeParse(await requestJson(provider, jobUrl, { headers: auth }, signal));
      if (!next.success || next.data.id !== created.data.id) {
        throw new ProviderError(provider, 200, "unexpected job answer shape");
      }
      job = next.data;
      input.onProgress?.(Math.min(0.95, 0.2 + (Date.now() - started) / Math.max(60_000, input.info.durationSec * 300)));
    }

    const transcript = Transcript.safeParse(await requestJson(provider, `${jobUrl}/transcript`, {
      headers: { ...auth, Accept: "application/vnd.rev.transcript.v1.0+json" },
    }, signal));
    if (!transcript.success) throw new ProviderError(provider, 200, "unexpected transcript answer shape");

    const segments = transcript.data.monologues.flatMap(({ elements }) => {
      const words: TimedWord[] = [];
      for (const element of elements) {
        if (element.type === "text") {
          words.push({ start: element.ts, end: element.end_ts, text: element.value });
        } else if (element.type === "punct" && words.length > 0) {
          // Punctuation has no timestamp; it belongs to the preceding timed word.
          words[words.length - 1].text += element.value;
        }
      }
      return groupWordsIntoSegments(words);
    }).map((segment) => ({
      ...segment,
      start: Math.max(0, Math.min(input.info.durationSec, segment.start)),
      end: Math.max(0, Math.min(input.info.durationSec, segment.end)),
    })).filter((segment) => segment.end > segment.start);
    const result: EngineOutput = {
      segments: toTimeline(segments), engine: "revai:machine", gaps: [],
      ...(job.language ? { language: job.language } : {}),
    };
    input.onProgress?.(1);
    return result;
  } catch (err) {
    if (deadline.signal.aborted && !input.signal?.aborted) {
      throw new ProviderError(provider, undefined, "timed out waiting for the transcript");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}
