import { spawn } from "node:child_process";
import { open, stat } from "node:fs/promises";
import { resolve } from "node:path";
import { parseSilencedetectOutput, type SilenceSpan } from "./chunking.js";
import type { AudioTrack } from "./types.js";

/** Every engine gets the same audio: 16 kHz, mono, 16-bit PCM WAV. */
export const SAMPLE_RATE = 16_000;
export const BYTES_PER_SECOND = SAMPLE_RATE * 2;

/** `CLIPY_FFMPEG` points at a specific ffmpeg; otherwise the one on PATH. */
export function ffmpegPath(): string {
  return process.env.CLIPY_FFMPEG || "ffmpeg";
}

interface RunResult {
  code: number | null;
  stderr: string;
}

function abortError(): Error {
  const err = new Error("Transcription was cancelled");
  err.name = "AbortError";
  return err;
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw abortError();
}

/** Run ffmpeg, keeping only the tail of stderr. Rejects clearly when ffmpeg is missing. */
function runFfmpeg(args: string[], signal?: AbortSignal, keepStderr = 64 * 1024): Promise<RunResult> {
  throwIfAborted(signal);
  return new Promise((resolve, reject) => {
    const proc = spawn(ffmpegPath(), args, { stdio: ["ignore", "ignore", "pipe"], windowsHide: true });
    let stderr = "";
    let processError: NodeJS.ErrnoException | undefined;
    const onAbort = () => {
      proc.kill("SIGKILL");
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    proc.stderr.setEncoding("utf8");
    proc.stderr.on("data", (d: string) => {
      stderr += d;
      if (stderr.length > keepStderr * 2) stderr = stderr.slice(-keepStderr);
    });
    proc.on("error", (err: NodeJS.ErrnoException) => {
      processError = err;
    });
    proc.once("close", (code) => {
      signal?.removeEventListener("abort", onAbort);
      // The caller can now remove temporary files that FFmpeg had open.
      if (signal?.aborted) {
        reject(abortError());
      } else if (processError) {
        reject(
          processError.code === "ENOENT"
            ? new Error(
                "ffmpeg was not found. Install ffmpeg (https://ffmpeg.org/download.html) " +
                  "and make sure it is on your PATH, or set CLIPY_FFMPEG to its full path.",
              )
            : new Error(`ffmpeg could not start: ${processError.code ?? processError.message}`),
        );
      } else {
        resolve({ code, stderr });
      }
    });
  });
}

/**
 * A local file as an ffmpeg input. Without the `file:` prefix a name such as
 * `take2:final.mp4` is read as protocol `take2`.
 */
export function ffmpegInput(path: string): string {
  return `file:${resolve(path)}`;
}

/** The input has no audio stream, so there is nothing to transcribe. */
export class NoAudioTrackError extends Error {
  constructor(inputPath: string) {
    super(`${inputPath} has no audio track to transcribe`);
    this.name = "NoAudioTrackError";
  }
}

/**
 * Why ffmpeg could not read a local input, or null when the cause is unknown.
 * The file system answers whether the path exists, is a folder or can be
 * opened: ffmpeg's wording for those differs by OS (on Windows a folder is
 * "Permission denied"), and a denied write to the output would read the same.
 * Only "not media" comes from ffmpeg. Never quotes ffmpeg's output.
 */
async function unreadableInput(inputPath: string, stderr: string): Promise<string | null> {
  try {
    if ((await stat(inputPath)).isDirectory()) return `${inputPath} is a folder`;
    await (await open(inputPath, "r")).close();
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return `${inputPath} does not exist`;
    if (code === "EACCES" || code === "EPERM") return `${inputPath} cannot be opened: permission denied`;
    return null;
  }
  if (/Invalid data found when processing input/i.test(stderr)) return `${inputPath} is not a video or audio file`;
  return null;
}

/**
 * The container's own duration line, indented exactly two spaces. Metadata is
 * printed before it and indented further, even on a value's continuation
 * lines, so a title that mentions a duration cannot match. No `m` flag: its
 * `^` would also match after a U+2028 inside a title.
 */
const DURATION_RE = /(?:^|\n) {2}Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)/;

/**
 * How long a media file is and whether it has audio, from ffmpeg's header
 * dump (the same ffmpeg as everything else here, so no ffprobe is needed).
 * If the header has no duration, FFmpeg measures it by decoding audio and
 * video to a null output. `durationSec` is null when neither works.
 */
export async function probeMedia(inputPath: string, signal?: AbortSignal): Promise<{ durationSec: number | null; hasAudio: boolean }> {
  const header = await runFfmpeg(["-hide_banner", "-nostdin", "-i", ffmpegInput(inputPath)], signal, 64 * 1024);
  const hasAudio = /Stream #\d+:\d+[^\n]*: Audio:/.test(header.stderr);
  const m = DURATION_RE.exec(header.stderr);
  if (m) return { durationSec: Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]), hasAudio };
  if (/No such file|Invalid data found|Permission denied|Is a directory|Error opening input/i.test(header.stderr)) {
    throw new Error((await unreadableInput(inputPath, header.stderr)) ?? `ffmpeg could not read ${inputPath}`);
  }
  // Copying packets can leave out_time_us unset when the source has no packet
  // timestamps, even though FFmpeg can time the decoded frames.
  const decode = await runFfmpeg(
    [
      "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-progress", "pipe:2",
      "-i", ffmpegInput(inputPath), "-map", "0:V?", "-map", "0:a?", "-f", "null", "-",
    ],
    signal,
    16 * 1024,
  );
  const times = [...decode.stderr.matchAll(/^out_time_us=(\d+)\r?$/gm)];
  return { durationSec: times.length > 0 ? Number(times[times.length - 1][1]) / 1e6 : null, hasAudio };
}

/** How many audio streams the file has, from ffmpeg's header dump. */
export async function countAudioTracks(inputPath: string, signal?: AbortSignal): Promise<number> {
  const header = await runFfmpeg(["-hide_banner", "-nostdin", "-i", ffmpegInput(inputPath)], signal, 64 * 1024);
  const streams = header.stderr.match(/Stream #\d+:\d+[^\n]*: Audio:/g) ?? [];
  if (streams.length === 0 && /No such file|Invalid data found|Permission denied|Error opening input/i.test(header.stderr)) {
    throw new Error(`ffmpeg could not read ${inputPath}`);
  }
  return streams.length;
}

/**
 * ffmpeg arguments that pick `track` from a file with `audioTracks` audio
 * streams: `-map 0:a:N` for one track, or an amix of every track. The mix
 * keeps each track's level (normalize=0), so speech is not turned down by
 * the number of tracks, and runs as long as the longest track.
 */
export function audioTrackArgs(inputPath: string, track: AudioTrack, audioTracks: number): string[] {
  if (track !== "mix" && !(Number.isInteger(track) && track >= 0)) {
    throw new Error(`audioTrack must be a whole number from 0, or "mix" (got ${String(track)})`);
  }
  if (audioTracks === 0) throw new NoAudioTrackError(inputPath);
  if (track === "mix") {
    if (audioTracks === 1) return ["-map", "0:a:0"];
    const inputs = Array.from({ length: audioTracks }, (_, i) => `[0:a:${i}]`).join("");
    return ["-filter_complex", `${inputs}amix=inputs=${audioTracks}:duration=longest:normalize=0[mix]`, "-map", "[mix]"];
  }
  if (track >= audioTracks) {
    const has = `${audioTracks} audio track${audioTracks === 1 ? "" : "s"}`;
    throw new Error(`${inputPath} has ${has}, so there is no audio track ${track} (tracks are numbered from 0)`);
  }
  return ["-map", `0:a:${track}`];
}

/**
 * ffmpeg: any video/audio file -> 16 kHz mono 16-bit WAV. Throws a clear error if ffmpeg is missing.
 * `track` picks one audio track or mixes them all; unset, ffmpeg picks one by its own rule.
 */
export async function extractAudio(inputPath: string, outWavPath: string, signal?: AbortSignal, track?: AudioTrack): Promise<void> {
  const select = track === undefined ? [] : audioTrackArgs(inputPath, track, await countAudioTracks(inputPath, signal));
  const { code, stderr } = await runFfmpeg(
    [
      "-hide_banner",
      "-nostdin",
      "-y",
      "-i",
      ffmpegInput(inputPath),
      ...select,
      "-vn",
      "-map_metadata",
      "-1",
      "-ac",
      "1",
      "-ar",
      String(SAMPLE_RATE),
      "-c:a",
      "pcm_s16le",
      "-f",
      "wav",
      `file:${resolve(outWavPath)}`,
    ],
    signal,
    4 * 1024,
  );
  if (code !== 0) {
    if (/does not contain any stream|Output file #0 does not contain|matches no streams/i.test(stderr)) throw new NoAudioTrackError(inputPath);
    throw new Error((await unreadableInput(inputPath, stderr)) ?? `ffmpeg could not read the audio in ${inputPath} (exit ${code})`);
  }
}

export interface WavInfo {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  dataOffset: number;
  dataBytes: number;
  durationSec: number;
}

/** Read a PCM WAV header (RIFF chunks, so extra LIST chunks are skipped). */
export async function readWavInfo(path: string): Promise<WavInfo> {
  const size = (await stat(path)).size;
  const fh = await open(path, "r");
  try {
    const head = Buffer.alloc(Math.min(size, 64 * 1024));
    await fh.read(head, 0, head.length, 0);
    if (head.toString("ascii", 0, 4) !== "RIFF" || head.toString("ascii", 8, 12) !== "WAVE") {
      throw new Error(`${path} is not a WAV file`);
    }
    let pos = 12;
    let fmt: { channels: number; sampleRate: number; bits: number } | null = null;
    while (pos + 8 <= head.length) {
      const id = head.toString("ascii", pos, pos + 4);
      const len = head.readUInt32LE(pos + 4);
      const body = pos + 8;
      if (id === "fmt ") {
        if (len < 16 || body + 16 > head.length || len > size - body) {
          throw new Error(`${path} has an incomplete WAV format chunk`);
        }
        const format = head.readUInt16LE(body);
        let supportedPcm = format === 1;
        if (format === 0xfffe) {
          if (len < 40 || body + 40 > head.length || len > size - body || head.readUInt16LE(body + 16) < 22) {
            throw new Error(`${path} has an incomplete WAV extensible format chunk`);
          }
          supportedPcm = head.subarray(body + 24, body + 40).equals(
            Buffer.from([1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]),
          );
        }
        if (!supportedPcm) {
          throw new Error(`${path} uses unsupported WAV encoding format ${format}; only PCM is supported`);
        }
        const channels = head.readUInt16LE(body + 2);
        const sampleRate = head.readUInt32LE(body + 4);
        const bits = head.readUInt16LE(body + 14);
        if (channels === 0 || sampleRate === 0 || bits === 0) {
          throw new Error(`${path} has invalid WAV format information`);
        }
        fmt = {
          channels,
          sampleRate,
          bits,
        };
      } else if (id === "data") {
        if (!fmt) break;
        // A streamed WAV can carry a placeholder length; trust the file size.
        const dataBytes = Math.min(len, size - body);
        const bytesPerSec = fmt.sampleRate * fmt.channels * (fmt.bits / 8);
        return {
          sampleRate: fmt.sampleRate,
          channels: fmt.channels,
          bitsPerSample: fmt.bits,
          dataOffset: body,
          dataBytes,
          durationSec: dataBytes / bytesPerSec,
        };
      }
      pos = body + len + (len % 2);
    }
    throw new Error(`${path} has no PCM data chunk`);
  } finally {
    await fh.close();
  }
}

/** A complete 16 kHz mono WAV file holding the given PCM bytes. */
export function wavFromPcm(pcm: Buffer, sampleRate = SAMPLE_RATE): Buffer {
  const header = Buffer.alloc(44);
  header.write("RIFF", 0, "ascii");
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8, "ascii");
  header.write("fmt ", 12, "ascii");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36, "ascii");
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

/** Cut [startSec, startSec + durSec) out of a 16-bit mono WAV as its own WAV file in memory. */
export async function readWavSlice(path: string, info: WavInfo, startSec: number, durSec: number): Promise<Buffer> {
  const frame = info.channels * (info.bitsPerSample / 8);
  const startByte = Math.min(info.dataBytes, Math.max(0, Math.round(startSec * info.sampleRate)) * frame);
  const endByte = Math.min(info.dataBytes, Math.round((startSec + durSec) * info.sampleRate) * frame);
  const len = Math.max(0, endByte - startByte);
  const pcm = Buffer.alloc(len);
  const fh = await open(path, "r");
  try {
    await fh.read(pcm, 0, len, info.dataOffset + startByte);
  } finally {
    await fh.close();
  }
  return wavFromPcm(pcm, info.sampleRate);
}

/** ffmpeg silencedetect over the WAV. Best effort: any failure means "no silences found". */
export async function detectSilences(
  wavPath: string,
  signal?: AbortSignal,
  totalSec?: number,
  noiseDb = -30,
  minSilenceSec = 0.4,
): Promise<SilenceSpan[]> {
  try {
    const { code, stderr } = await runFfmpeg(
      ["-hide_banner", "-nostats", "-nostdin", "-i", ffmpegInput(wavPath), "-af", `silencedetect=noise=${noiseDb}dB:d=${minSilenceSec}`, "-f", "null", "-"],
      signal,
      16 * 1024 * 1024,
    );
    if (code !== 0) return [];
    return parseSilencedetectOutput(stderr, totalSec);
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    return [];
  }
}

/** Mean volume of the WAV in dBFS (ffmpeg volumedetect), or null when it cannot be measured. */
export async function measureMeanVolume(wavPath: string, signal?: AbortSignal): Promise<number | null> {
  try {
    const { code, stderr } = await runFfmpeg(
      ["-hide_banner", "-nostats", "-nostdin", "-i", ffmpegInput(wavPath), "-af", "volumedetect", "-f", "null", "-"],
      signal,
      64 * 1024,
    );
    if (code !== 0) return null;
    const m = /mean_volume:\s*(-?[0-9.]+|-inf) dB/.exec(stderr);
    if (!m || m[1] === "-inf") return null;
    const db = Number(m[1]);
    return Number.isFinite(db) ? db : null;
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    return null;
  }
}

/** A recording whose mean volume is under this is quiet: its silence thresholds follow it down. */
export const QUIET_MEAN_DB = -35;

/**
 * Silence thresholds for one recording, from its mean volume.
 *
 * - `quiet`: the mean is under QUIET_MEAN_DB. Normal speech (a mic take
 *   averages about -25 dB) is not quiet.
 * - `splitDb` finds the pauses to cut long audio at, and decides that a
 *   piece holds nothing worth sending to an engine that invents words in
 *   silence. -30 dB, or for a quiet recording 12 dB under its mean, so speech
 *   peaking around -31 dBFS is not one long "silence".
 * - `skipDb` decides that a piece holds no speech at all. Skipping loses
 *   words when it is wrong, so it is far stricter: at most -50 dB and 30 dB
 *   under the mean.
 */
export function silenceThresholds(meanDb: number | null): { splitDb: number; skipDb: number; quiet: boolean } {
  if (meanDb === null || !Number.isFinite(meanDb)) return { splitDb: -30, skipDb: -50, quiet: false };
  const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
  const quiet = meanDb < QUIET_MEAN_DB;
  return { splitDb: quiet ? clamp(meanDb - 12, -70, -30) : -30, skipDb: clamp(meanDb - 30, -80, -50), quiet };
}
