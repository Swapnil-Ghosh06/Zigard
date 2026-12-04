import type { AnalyzeResponse, ErrorCode, ModelOption } from "./types";

function defaultApiBase(): string {
  const configured = import.meta.env.VITE_API_BASE as string | undefined;
  if (configured && configured.trim()) {
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && window.location.hostname === "127.0.0.1") {
    return "http://127.0.0.1:8000";
  }
  return "http://localhost:8000";
}

export const API_BASE = defaultApiBase();

export interface SampleEndpoints {
  realUrl: string | null;
  clonedUrl: string | null;
  exampleUrl: string | null;
}

export class ApiRequestError extends Error {
  readonly code: ErrorCode;
  readonly isNetworkError: boolean;

  constructor(code: ErrorCode, message: string, isNetworkError = false) {
    super(message);
    this.code = code;
    this.isNetworkError = isNetworkError;
  }
}

export async function fetchModels(): Promise<ModelOption[]> {
  const res = await fetch(`${API_BASE}/models`);
  if (!res.ok) {
    throw new Error(`GET /models failed (${res.status})`);
  }
  const data = (await res.json()) as { models?: ModelOption[] };
  return Array.isArray(data.models) ? data.models : [];
}

function normalizeErrorCode(code: string | undefined): ErrorCode {
  switch (code) {
    case "too_short":
    case "no_speech":
    case "unreadable":
    case "too_large":
    case "too_long":
    case "empty":
    case "unknown_model":
    case "model_unavailable":
      return code;
    default:
      return "unknown";
  }
}

export function analyzeRecording(
  file: File,
  modelId: string | undefined,
  onUploadProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<AnalyzeResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/analyze`);

    const onAbort = () => {
      xhr.abort();
      reject(new DOMException("Aborted", "AbortError"));
    };

    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onUploadProgress?.(Math.min(1, event.loaded / event.total));
      }
    };

    xhr.upload.onloadend = () => {
      onUploadProgress?.(1);
    };

    xhr.onload = () => {
      signal?.removeEventListener("abort", onAbort);

      if (xhr.status === 0) {
        reject(
          new ApiRequestError(
            "network",
            "Zigard isn't reachable right now. Try again in a minute.",
            true,
          ),
        );
        return;
      }

      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        body = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && body && typeof body === "object") {
        resolve(body as AnalyzeResponse);
        return;
      }

      const detail =
        body && typeof body === "object" && "detail" in body
          ? (body as { detail?: { code?: string; message?: string } }).detail
          : undefined;

      if (detail && typeof detail.message === "string") {
        reject(new ApiRequestError(normalizeErrorCode(detail.code), detail.message, false));
        return;
      }

      reject(
        new ApiRequestError(
          "unknown",
          "Something went wrong on our side. Try another file or try again later.",
          false,
        ),
      );
    };

    xhr.onerror = () => {
      signal?.removeEventListener("abort", onAbort);
      reject(
        new ApiRequestError(
          "network",
          "Zigard isn't reachable right now. Try again in a minute.",
          true,
        ),
      );
    };

    xhr.ontimeout = () => {
      signal?.removeEventListener("abort", onAbort);
      reject(
        new ApiRequestError(
          "network",
          "Zigard isn't reachable right now. Try again in a minute.",
          true,
        ),
      );
    };

    const form = new FormData();
    form.append("file", file);
    if (modelId) {
      form.append("model", modelId);
    }
    xhr.send(form);
  });
}

async function probeAudioUrl(url: string, signal?: AbortSignal): Promise<string | null> {
  try {
    const res = await fetch(url, { method: "HEAD", signal });
    if (!res.ok) return null;
    const ct = (res.headers.get("Content-Type") || "").toLowerCase();
    if (ct.includes("text/html")) return null;
    return url;
  } catch {
    return null;
  }
}

export async function detectAvailableSamples(signal?: AbortSignal): Promise<SampleEndpoints> {
  const [apiReal, apiCloned] = await Promise.all([
    probeAudioUrl(`${API_BASE}/samples/real`, signal),
    probeAudioUrl(`${API_BASE}/samples/cloned`, signal),
  ]);

  if (apiReal && apiCloned) {
    const exampleUrl = await probeAudioUrl("/samples/example-hindi.wav", signal);
    return { realUrl: apiReal, clonedUrl: apiCloned, exampleUrl };
  }

  const [devReal, devCloned, devExample] = await Promise.all([
    probeAudioUrl("/samples/real-hindi.m4a", signal),
    probeAudioUrl("/samples/cloned-hindi.wav", signal),
    probeAudioUrl("/samples/example-hindi.wav", signal),
  ]);

  return {
    realUrl: apiReal ?? devReal,
    clonedUrl: apiCloned ?? devCloned,
    exampleUrl: devExample,
  };
}

export async function fetchSampleFile(
  url: string,
  filename: string,
  signal?: AbortSignal,
): Promise<File> {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new ApiRequestError(
      "unknown",
      "Something went wrong on our side. Try another file or try again later.",
      false,
    );
  }
  const ct = (res.headers.get("Content-Type") || "").toLowerCase();
  if (ct.includes("text/html")) {
    throw new ApiRequestError(
      "unknown",
      "Something went wrong on our side. Try another file or try again later.",
      false,
    );
  }
  const blob = await res.blob();
  const mime = ct || blob.type || "audio/wav";
  return new File([blob], filename, { type: mime });
}
