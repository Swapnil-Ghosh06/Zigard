import type { PeakPair } from "./types";

const TARGET_PEAK_BINS = 640;

export function formatClock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

export async function decodeWaveformPeaks(file: File): Promise<PeakPair[] | null> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return null;

  const ctx = new AudioCtx();
  try {
    const buffer = await file.arrayBuffer();
    const audioBuffer = await ctx.decodeAudioData(buffer);
    const length = audioBuffer.length;
    if (length === 0) return null;

    const channels = audioBuffer.numberOfChannels;
    const channelData: Float32Array[] = [];
    for (let c = 0; c < channels; c += 1) {
      channelData.push(audioBuffer.getChannelData(c));
    }

    const bins = Math.min(TARGET_PEAK_BINS, Math.max(80, length));
    const raw: PeakPair[] = new Array(bins);
    let globalMax = 0;

    for (let b = 0; b < bins; b += 1) {
      const start = Math.floor((b * length) / bins);
      const end = Math.max(start + 1, Math.floor(((b + 1) * length) / bins));
      let minVal = 1;
      let maxVal = -1;
      const step = Math.max(1, Math.floor((end - start) / 64));

      for (let i = start; i < end; i += step) {
        let sum = 0;
        for (let c = 0; c < channels; c += 1) {
          sum += channelData[c][i];
        }
        const sample = sum / channels;
        if (sample < minVal) minVal = sample;
        if (sample > maxVal) maxVal = sample;
      }

      if (minVal > maxVal) {
        minVal = 0;
        maxVal = 0;
      }
      raw[b] = [minVal, maxVal];
      globalMax = Math.max(globalMax, Math.abs(minVal), Math.abs(maxVal));
    }

    const scale = globalMax > 0.02 ? 1 / globalMax : 1;
    return raw.map(([mn, mx]) => [
      Math.max(-1, mn * scale),
      Math.min(1, mx * scale),
    ]);
  } catch {
    return null;
  } finally {
    await ctx.close().catch(() => undefined);
  }
}

export function resamplePeaks(peaks: PeakPair[], columns: number): PeakPair[] {
  if (peaks.length === 0 || columns <= 0) return [];
  if (peaks.length === columns) return peaks;

  const out: PeakPair[] = new Array(columns);
  for (let x = 0; x < columns; x += 1) {
    const start = Math.floor((x * peaks.length) / columns);
    const end = Math.max(start + 1, Math.floor(((x + 1) * peaks.length) / columns));
    let mn = 1;
    let mx = -1;
    for (let i = start; i < end; i += 1) {
      if (peaks[i][0] < mn) mn = peaks[i][0];
      if (peaks[i][1] > mx) mx = peaks[i][1];
    }
    out[x] = [mn, mx];
  }
  return out;
}
