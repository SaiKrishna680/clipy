import { execFileSync } from "node:child_process";
import { chmodSync, copyFileSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { countAudioTracks, detectSilences, extractAudio, measureMeanVolume, probeMedia, readWavInfo, readWavSlice } from "../src/audio.js";
import { transcribe } from "../src/index.js";
import type { AudioTrack } from "../src/types.js";
import { ffmpeg, hasFfmpeg, tempDir } from "./helpers.js";

const dir = tempDir();
const video = join(dir, "clip.mp4");
const gappy = join(dir, "gappy.m4a");
const silentVideo = join(dir, "silent.mp4");

function ff(args: string[]) {
  execFileSync(ffmpeg, ["-hide_banner", "-loglevel", "error", "-y", ...args]);
}

beforeAll(() => {
  if (!hasFfmpeg) return;
  // 3 s of 48 kHz stereo tone with a small video track.
  ff(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=3", "-ac", "2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", video]);
  // tone 2 s, silence 2 s, tone 2 s
  ff([
    "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=2",
    "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
    "-filter_complex", "[0:a]aresample=44100[a];[2:a]aresample=44100[c];[a][1:a][c]concat=n=3:v=0:a=1",
    "-c:a", "aac", gappy,
  ]);
  ff(["-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", silentVideo]);
});

describe("extractAudio", () => {
  const prev = process.env.CLIPY_FFMPEG;
  afterEach(() => {
    if (prev === undefined) delete process.env.CLIPY_FFMPEG;
    else process.env.CLIPY_FFMPEG = prev;
  });

  it.runIf(hasFfmpeg)("turns a video into 16 kHz mono 16-bit WAV", async () => {
    const out = join(dir, "clip.wav");
    await extractAudio(video, out);
    const info = await readWavInfo(out);
    expect(info).toMatchObject({ sampleRate: 16000, channels: 1, bitsPerSample: 16 });
    expect(info.durationSec).toBeGreaterThan(2.9);
    expect(info.durationSec).toBeLessThan(3.2);
    const slice = await readWavSlice(out, info, 1, 0.5);
    expect(slice.readUInt32LE(40)).toBe(16000);
  });

  it("says clearly when ffmpeg is missing", async () => {
    process.env.CLIPY_FFMPEG = "/nonexistent/ffmpeg";
    await expect(extractAudio(video, join(dir, "x.wav"))).rejects.toThrow(/ffmpeg was not found/);
  });

  it.runIf(hasFfmpeg)("says clearly when the file has no audio", async () => {
    await expect(extractAudio(silentVideo, join(dir, "y.wav"))).rejects.toThrow(/no audio track/);
  });

  it("can be cancelled", async () => {
    const ac = new AbortController();
    ac.abort();
    await expect(extractAudio(video, join(dir, "z.wav"), ac.signal)).rejects.toThrow(/cancelled/);
  });
});

describe.skipIf(!hasFfmpeg)("probeMedia", () => {
  it("reports the full transcript gap for a raw H.264 video with no container timestamps", async () => {
    const rawVideo = join(dir, "untimed.h264");
    ff(["-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=2", "-c:v", "libx264", "-f", "h264", rawVideo]);

    expect((await transcribe(rawVideo, { kind: "none" })).gaps).toEqual([
      { startMs: 0, endMs: 2000, reason: "transcription off" },
    ]);
    expect((await transcribe(rawVideo, { kind: "local", model: "english-fast" })).gaps).toEqual([
      { startMs: 0, endMs: 2000, reason: "no audio track" },
    ]);
  });

  it.each([
    ["on one line", "Demo - Duration: 00:42:00.00"],
    ["on its own line", "Demo\n  Duration: 00:42:00.00"],
    ["after a Unicode line separator", "Demo\u2028  Duration: 00:42:00.00"],
  ])("ignores a duration written in the title %s", async (_name, title) => {
    const titled = join(dir, "titled.mkv");
    ff(["-f", "lavfi", "-i", "color=s=64x64:r=10:d=1", "-c:v", "mpeg4", "-metadata", `title=${title}`, titled]);
    expect((await probeMedia(titled)).durationSec).toBe(1);
  });
});

describe.skipIf(!hasFfmpeg)("extractAudio with more than one audio track", () => {
  // A take that keeps two sounds apart: track 0 is stereo silence (the system
  // sound), track 1 a mono tone (the microphone). On its own ffmpeg picks the
  // track with the most channels, so the tone is left out.
  const twoTracks = join(dir, "two-tracks.mp4");
  const meanDb = async (track: AudioTrack | undefined, name: string) => {
    const out = join(dir, name);
    await extractAudio(twoTracks, out, undefined, track);
    // AAC silence decodes to about -91 dB rather than -inf; null means -inf.
    return (await measureMeanVolume(out)) ?? -Infinity;
  };

  beforeAll(() => {
    ff([
      "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=3",
      "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
      "-map", "0:a", "-map", "1:a", "-c:a", "aac", twoTracks,
    ]);
  });

  it("counts the audio tracks", async () => {
    expect(await countAudioTracks(twoTracks)).toBe(2);
    expect(await countAudioTracks(video)).toBe(1);
    expect(await countAudioTracks(silentVideo)).toBe(0);
  });

  it("keeps ffmpeg's own pick by default, which here is the silent track", async () => {
    expect(await meanDb(undefined, "track-default.wav")).toBeLessThan(-60);
  });

  it("takes the track asked for", async () => {
    expect(await meanDb(0, "track-0.wav")).toBeLessThan(-60);
    expect(await meanDb(1, "track-1.wav")).toBeGreaterThan(-35);
  });

  it("mixes every track, so the tone is in", async () => {
    expect(await meanDb("mix", "track-mix.wav")).toBeGreaterThan(-35);
  });

  it("says clearly when the track does not exist", async () => {
    await expect(extractAudio(twoTracks, join(dir, "track-2.wav"), undefined, 2)).rejects.toThrow(
      /has 2 audio tracks, so there is no audio track 2 \(tracks are numbered from 0\)/,
    );
  });

  it("refuses a track that is not a whole number from 0", async () => {
    await expect(extractAudio(twoTracks, join(dir, "track-bad.wav"), undefined, -1)).rejects.toThrow(/whole number from 0/);
    await expect(extractAudio(twoTracks, join(dir, "track-bad.wav"), undefined, 1.5)).rejects.toThrow(/whole number from 0/);
  });

  it("still reports a file with no audio as having no audio track", async () => {
    await expect(extractAudio(silentVideo, join(dir, "track-none.wav"), undefined, "mix")).rejects.toThrow(/no audio track/);
  });
});

describe("detectSilences", () => {
  it.runIf(hasFfmpeg)("finds the silent stretch", async () => {
    const wav = join(dir, "gappy.wav");
    await extractAudio(gappy, wav);
    const spans = await detectSilences(wav);
    expect(spans.length).toBeGreaterThanOrEqual(1);
    const mid = spans.find((s) => s.startSec > 1.5 && s.endSec < 4.5);
    expect(mid).toBeDefined();
    expect(mid!.endSec - mid!.startSec).toBeGreaterThan(1.5);
  });
});

describe("transcribe with transcription off", () => {
  it.runIf(hasFfmpeg)("returns no segments and one gap over the file, and cleans up its temp folder", async () => {
    const prevTmpdir = process.env.TMPDIR;
    const prevTemp = process.env.TEMP;
    const prevTmp = process.env.TMP;
    const scratch = tempDir();
    process.env.TMPDIR = scratch;
    process.env.TEMP = scratch;
    process.env.TMP = scratch;
    const stages: string[] = [];
    let r;
    try {
      expect(tmpdir()).toBe(scratch);
      r = await transcribe(video, { kind: "none" }, { onProgress: (p) => stages.push(p.stage) });
    } finally {
      if (prevTmpdir === undefined) delete process.env.TMPDIR;
      else process.env.TMPDIR = prevTmpdir;
      if (prevTemp === undefined) delete process.env.TEMP;
      else process.env.TEMP = prevTemp;
      if (prevTmp === undefined) delete process.env.TMP;
      else process.env.TMP = prevTmp;
    }
    expect(r.segments).toEqual([]);
    expect(r.engine).toBe("none");
    expect(r.gaps).toHaveLength(1);
    expect(r.gaps[0]).toMatchObject({ startMs: 0, reason: "transcription off" });
    expect(r.gaps[0].endMs).toBeGreaterThan(2900);
    expect(stages).toContain("extract");
    expect(readdirSync(scratch)).toEqual([]);
  });
});

describe.skipIf(!hasFfmpeg)("an input ffmpeg cannot read", () => {
  // `none` fails while probing the length; a hosted kind fails while extracting
  // the audio, before any request (nothing listens on port 9).
  const kinds = [
    ["transcription off", { kind: "none" }],
    ["a hosted kind", { kind: "openai-compatible", baseUrl: "http://127.0.0.1:9", apiKey: "k", model: "m" }],
  ] as const;

  describe.each(kinds)("with %s", (_label, config) => {
    it("says when the file does not exist", async () => {
      const missing = join(dir, "missing.mp4");
      await expect(transcribe(missing, config)).rejects.toThrow(`${missing} does not exist`);
    });

    it("says when the file is not a video or audio file", async () => {
      const text = join(dir, "notes.txt");
      writeFileSync(text, "just some text\n");
      await expect(transcribe(text, config)).rejects.toThrow(`${text} is not a video or audio file`);
    });

    // On Windows ffmpeg reports a folder as "Permission denied", not "Is a directory".
    it("says when the path is a folder", async () => {
      const folder = tempDir();
      await expect(transcribe(folder, config)).rejects.toThrow(`${folder} is a folder`);
    });

    // Windows ignores the mode bits and root reads anything, so only a POSIX user can check this.
    it.skipIf(process.platform === "win32" || process.getuid?.() === 0)("says when the file cannot be opened", async () => {
      const locked = join(tempDir(), "locked.mp4");
      copyFileSync(video, locked);
      chmodSync(locked, 0o000);
      await expect(transcribe(locked, config)).rejects.toThrow(`${locked} cannot be opened: permission denied`);
    });
  });
});
