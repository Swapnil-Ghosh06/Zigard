export type Verdict = "likely_real" | "unsure" | "likely_cloned";

export type WindowLevel = "real" | "unsure" | "cloned" | "silence";

export interface TimelineSegment {
  start_s: number;
  end_s: number;
  level: WindowLevel;
}

export interface SuspiciousRange {
  start_s: number;
  end_s: number;
  level: "unsure" | "cloned";
  label: string;
}

export interface ModelOption {
  id: string;
  label: string;
  default?: boolean;
}

export interface SampleEntry {
  id: string;
  label: string;
  credit: string;
  media_type: string;
  url: string;
  available: boolean;
}

export interface AnalyzeResponse {
  verdict: Verdict;
  headline: string;
  reason: string;
  notes: string[];
  seconds: number;
  timeline: TimelineSegment[];
  suspicious: SuspiciousRange[];
  model: {
    id: string;
    label: string;
  };
}

export type PeakPair = [number, number];

export type ErrorCode =
  | "too_short"
  | "no_speech"
  | "unreadable"
  | "too_large"
  | "too_long"
  | "empty"
  | "unknown_model"
  | "model_unavailable"
  | "network"
  | "unknown";

export interface AppErrorState {
  code: ErrorCode;
  message: string;
  file: File | null;
  modelId?: string;
}
