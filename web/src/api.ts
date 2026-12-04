import type { AnalyzeResponse, ErrorCode, ModelOption, SampleEntry } from "./types";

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

export class ApiRequestError extends Error {
  readonly code: ErrorCode;
  readonly isNetworkError: boolean;

  constructor(code: ErrorCode, message: string, isNetworkError = false) {
    super(message);
    this.code = code;
    this.isNetworkError = isNetworkError;
  }
}

export async function fetchModels(signal?: AbortSignal): Promise<ModelOption[]> {
  const res = await fetch(`${API_BASE}/models`, { signal });
  if (!res.ok) {
    throw new Error(`GET /models failed (${res.status})`);
  }
  const data = (await res.json()) as { models?: ModelOption[] };
  return Array.isArray(data.models) ? data.models : [];
}

export async function fetchSamples(signal?: AbortSignal): Promise<SampleEntry[]> {
  const res = await fetch(`${API_BASE}/samples`, { signal });
  if (!res.ok) {
    throw new Error(`GET /samples failed (${res.status})`);
  }
  const data = (await res.json()) as { samples?: SampleEntry[] };
  return Array.isArray(data.samples) ? data.samples : [];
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

export function resolveApiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) {
    return pathOrUrl;
  }
  const suffix = pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`;
  return `${API_BASE}${suffix}`;
}

export async function fetchSampleFile(
  sample: Pick<SampleEntry, "url" | "id" | "media_type">,
  signal?: AbortSignal,
): Promise<File> {
  const res = await fetch(resolveApiUrl(sample.url), { signal });
  if (!res.ok) {
    let message = "Something went wrong on our side. Try another file or try again later.";
    let code: ErrorCode = "unknown";
    try {
      const body = (await res.json()) as { detail?: { code?: string; message?: string } };
      if (body?.detail?.message) {
        message = body.detail.message;
        code = normalizeErrorCode(body.detail.code);
      }
    } catch {
      // ignore non-JSON error bodies
    }
    throw new ApiRequestError(code, message, false);
  }
  const blob = await res.blob();
  const mime = res.headers.get("Content-Type") || sample.media_type || blob.type || "audio/wav";
  const ext = mime.includes("flac") ? "flac" : mime.includes("mp4") ? "m4a" : "wav";
  return new File([blob], `zigard-sample-${sample.id}.${ext}`, { type: mime });
}
