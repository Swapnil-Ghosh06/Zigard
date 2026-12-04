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

      if (xhr.status === 413) {
        reject(
          new ApiRequestError(
            "too_large",
            "That file is too big. The limit is 50 MB.",
            false,
          ),
        );
        return;
      }

      if (xhr.status === 503) {
        reject(
          new ApiRequestError(
            "model_unavailable",
            "Zigard can't analyse recordings right now. Please try again later.",
            false,
          ),
        );
        return;
      }

      reject(
        new ApiRequestError(
          "network",
          "Zigard isn't reachable right now. Try again in a minute.",
          true,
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

export async function fetchSampleFile(url: string, filename: string): Promise<File> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new ApiRequestError(
      "unreadable",
      "We couldn't load that sample recording right now.",
      false,
    );
  }
  const blob = await res.blob();
  const mime = res.headers.get("Content-Type") || blob.type || "audio/wav";
  return new File([blob], filename, { type: mime });
}
