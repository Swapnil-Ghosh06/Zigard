import { useCallback, useEffect, useRef, useState } from "react";
import {
  analyzeRecording,
  ApiRequestError,
  detectAvailableSamples,
  fetchModels,
  fetchSampleFile,
  type SampleEndpoints,
} from "./api";
import { decodeWaveformPeaks } from "./audio";
import { AnalyzingView } from "./components/AnalyzingView";
import { ErrorView } from "./components/ErrorView";
import { LandingView } from "./components/LandingView";
import { NavBar } from "./components/NavBar";
import { ResultView } from "./components/ResultView";
import {
  EXAMPLE_CALL_NAME,
  EXAMPLE_CALL_PEAKS,
  EXAMPLE_CALL_RESULT,
  SAMPLE_CLONED_NAME,
  SAMPLE_REAL_NAME,
} from "./sampleData";
import type { AnalyzeResponse, AppErrorState, ModelOption, PeakPair } from "./types";

type ScreenState =
  | { kind: "landing" }
  | { kind: "analyzing"; fileName: string; uploadFraction: number }
  | { kind: "result"; result: AnalyzeResponse; file: File | null; peaks: PeakPair[] | null }
  | { kind: "error"; error: AppErrorState };

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [models, setModels] = useState<ModelOption[]>([]);
  const [defaultModelId, setDefaultModelId] = useState<string>("");
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [samples, setSamples] = useState<SampleEndpoints>({
    realUrl: null,
    clonedUrl: null,
    exampleUrl: null,
  });
  const [screen, setScreen] = useState<ScreenState>({ kind: "landing" });
  const [reanalyzing, setReanalyzing] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchModels()
      .then((list) => {
        if (ctrl.signal.aborted || list.length === 0) return;
        setModels(list);
        const def = list.find((m) => m.default) ?? list[0];
        setDefaultModelId(def.id);
        setSelectedModelId((prev) => prev || def.id);
      })
      .catch(() => {
        // Fallback smoothly if API isn't up on initial load
      });

    detectAvailableSamples(ctrl.signal)
      .then((found) => {
        if (!ctrl.signal.aborted) {
          setSamples(found);
        }
      })
      .catch(() => {
        // Sample buttons remain hidden when unavailable
      });

    return () => ctrl.abort();
  }, []);

  // Normalize direct loads of /result back to / once on initial mount
  useEffect(() => {
    if (window.location.pathname === "/result") {
      window.history.replaceState(null, "", "/");
    }
  }, []);

  useEffect(() => {
    const onPopState = () => {
      if (window.location.pathname !== "/result") {
        abortRef.current?.abort();
        setReanalyzing(false);
        setSelectedModelId(defaultModelId);
        setScreen({ kind: "landing" });
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [defaultModelId]);

  const pushResultUrl = () => {
    if (window.location.pathname !== "/result") {
      window.history.pushState(null, "", "/result");
    }
  };

  const resetToLanding = useCallback(() => {
    abortRef.current?.abort();
    setReanalyzing(false);
    setSelectedModelId(defaultModelId);
    setScreen({ kind: "landing" });
    if (window.location.pathname !== "/") {
      window.history.pushState(null, "", "/");
    }
  }, [defaultModelId]);

  const runAnalysisWithController = useCallback(
    async (
      file: File,
      ctrl: AbortController,
      modelIdOverride?: string,
      keepResultWhileRunning = false,
    ) => {
      const modelToUse = modelIdOverride ?? (selectedModelId || undefined);
      if (keepResultWhileRunning) {
        setReanalyzing(true);
      } else {
        pushResultUrl();
        setScreen({ kind: "analyzing", fileName: file.name, uploadFraction: 0 });
      }

      const peaksPromise = decodeWaveformPeaks(file);

      try {
        const result = await analyzeRecording(
          file,
          modelToUse,
          (fraction) => {
            if (!keepResultWhileRunning && !ctrl.signal.aborted) {
              setScreen({ kind: "analyzing", fileName: file.name, uploadFraction: fraction });
            }
          },
          ctrl.signal,
        );
        const peaks = await peaksPromise;
        if (ctrl.signal.aborted) return;

        setSelectedModelId(result.model.id);
        setReanalyzing(false);
        setScreen({ kind: "result", result, file, peaks });
      } catch (err) {
        if (ctrl.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        setReanalyzing(false);
        if (err instanceof ApiRequestError) {
          setScreen({
            kind: "error",
            error: {
              code: err.code,
              message: err.message,
              file,
              modelId: modelToUse,
            },
          });
        } else {
          setScreen({
            kind: "error",
            error: {
              code: "network",
              message: "Zigard isn't reachable right now. Try again in a minute.",
              file,
              modelId: modelToUse,
            },
          });
        }
      }
    },
    [selectedModelId],
  );

  const runAnalysis = useCallback(
    (file: File, modelIdOverride?: string, keepResultWhileRunning = false) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      return runAnalysisWithController(file, ctrl, modelIdOverride, keepResultWhileRunning);
    },
    [runAnalysisWithController],
  );

  const openFilePicker = () => {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
      fileInputRef.current.click();
    }
  };

  const handleRunSample = async (url: string | null, filename: string) => {
    if (!url) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    pushResultUrl();
    setScreen({ kind: "analyzing", fileName: filename, uploadFraction: 0 });
    try {
      const sampleFile = await fetchSampleFile(url, filename, ctrl.signal);
      if (ctrl.signal.aborted) return;
      await runAnalysisWithController(sampleFile, ctrl);
    } catch (err) {
      if (ctrl.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
        return;
      }
      const msg =
        err instanceof ApiRequestError
          ? err.message
          : "Something went wrong on our side. Try another file or try again later.";
      setScreen({
        kind: "error",
        error: {
          code: err instanceof ApiRequestError ? err.code : "unknown",
          message: msg,
          file: null,
        },
      });
    }
  };

  const handleOpenExampleResult = () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    pushResultUrl();
    setSelectedModelId(EXAMPLE_CALL_RESULT.model.id);
    setScreen({
      kind: "result",
      result: EXAMPLE_CALL_RESULT,
      file: null,
      peaks: EXAMPLE_CALL_PEAKS,
    });

    if (!samples.exampleUrl) return;
    fetchSampleFile(samples.exampleUrl, EXAMPLE_CALL_NAME, ctrl.signal)
      .then(async (exFile) => {
        if (ctrl.signal.aborted) return;
        const peaks = await decodeWaveformPeaks(exFile);
        if (ctrl.signal.aborted) return;
        setScreen((curr) =>
          curr.kind === "result" && curr.result === EXAMPLE_CALL_RESULT
            ? { ...curr, file: exFile, peaks: peaks ?? curr.peaks }
            : curr,
        );
      })
      .catch(() => {
        // Precomputed result and waveform render even if sample fetch fails
      });
  };

  return (
    <div className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        tabIndex={-1}
        aria-hidden="true"
        accept="audio/*,.mp3,.m4a,.wav,.ogg,.flac,.aac,.webm"
        className="sr-only"
        onChange={(e) => {
          const picked = e.target.files?.[0];
          if (picked) {
            void runAnalysis(picked);
          }
        }}
      />

      <NavBar mode={screen.kind === "landing" ? "landing" : "result"} onReset={resetToLanding} />

      <main className="site-main">
        {screen.kind === "landing" && (
          <LandingView
            hasRealSample={Boolean(samples.realUrl)}
            hasClonedSample={Boolean(samples.clonedUrl)}
            onPickFile={openFilePicker}
            onDropFile={(f) => void runAnalysis(f)}
            onRunRealSample={() => void handleRunSample(samples.realUrl, SAMPLE_REAL_NAME)}
            onRunClonedSample={() => void handleRunSample(samples.clonedUrl, SAMPLE_CLONED_NAME)}
            onOpenExampleResult={handleOpenExampleResult}
          />
        )}

        {screen.kind === "analyzing" && (
          <AnalyzingView fileName={screen.fileName} uploadFraction={screen.uploadFraction} />
        )}

        {screen.kind === "result" && (
          <ResultView
            result={screen.result}
            file={screen.file}
            peaks={screen.peaks}
            models={models}
            selectedModelId={selectedModelId || screen.result.model.id}
            reanalyzing={reanalyzing}
            onChangeModel={(nextModel) => {
              if (screen.file) {
                setSelectedModelId(nextModel);
                void runAnalysis(screen.file, nextModel, true);
              }
            }}
          />
        )}

        {screen.kind === "error" && (
          <ErrorView
            error={screen.error}
            onRetry={() => {
              if (screen.error.file) {
                void runAnalysis(screen.error.file, screen.error.modelId);
              }
            }}
            onPickFile={openFilePicker}
            onDropFile={(f) => void runAnalysis(f)}
          />
        )}
      </main>
    </div>
  );
}
