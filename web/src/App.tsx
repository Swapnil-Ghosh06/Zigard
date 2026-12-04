import { useCallback, useEffect, useRef, useState } from "react";
import {
  analyzeRecording,
  ApiRequestError,
  fetchModels,
  fetchSampleFile,
  fetchSamples,
} from "./api";
import { decodeWaveformPeaks } from "./audio";
import { AnalyzingView } from "./components/AnalyzingView";
import { ErrorView } from "./components/ErrorView";
import { LandingView } from "./components/LandingView";
import { NavBar } from "./components/NavBar";
import { ResultView } from "./components/ResultView";
import {
  EXAMPLE_FALLBACK_CREDIT,
  EXAMPLE_FALLBACK_PEAKS,
  EXAMPLE_FALLBACK_RESULT,
} from "./sampleData";
import type { AnalyzeResponse, AppErrorState, ModelOption, PeakPair, SampleEntry } from "./types";

interface CachedExample {
  result: AnalyzeResponse;
  file: File;
  peaks: PeakPair[] | null;
  credit: string;
}

type ScreenState =
  | { kind: "landing" }
  | { kind: "analyzing"; fileName: string; uploadFraction: number }
  | {
      kind: "result";
      result: AnalyzeResponse;
      file: File | null;
      peaks: PeakPair[] | null;
      sampleCredit: string | null;
    }
  | { kind: "error"; error: AppErrorState };

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [models, setModels] = useState<ModelOption[]>([]);
  const [defaultModelId, setDefaultModelId] = useState<string>("");
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [availableSamples, setAvailableSamples] = useState<SampleEntry[]>([]);
  const [cachedExample, setCachedExample] = useState<CachedExample | null>(null);
  const [screen, setScreen] = useState<ScreenState>({ kind: "landing" });
  const [reanalyzing, setReanalyzing] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();

    fetchModels(ctrl.signal)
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

    fetchSamples(ctrl.signal)
      .then(async (entries) => {
        if (ctrl.signal.aborted) return;
        const avail = entries.filter((entry) => entry.available);
        setAvailableSamples(avail);

        const clonedSample = avail.find((entry) => entry.id === "cloned");
        if (!clonedSample) return;

        const sampleFile = await fetchSampleFile(clonedSample, ctrl.signal);
        if (ctrl.signal.aborted) return;
        const [peaks, result] = await Promise.all([
          decodeWaveformPeaks(sampleFile),
          analyzeRecording(sampleFile, undefined, undefined, ctrl.signal),
        ]);
        if (ctrl.signal.aborted) return;

        setCachedExample({
          result,
          file: sampleFile,
          peaks,
          credit: clonedSample.credit,
        });
      })
      .catch(() => {
        // Keep static fallback for landing strip and hide sample buttons if unreachable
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
      sampleCredit: string | null = null,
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
        setScreen({ kind: "result", result, file, peaks, sampleCredit });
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
    (
      file: File,
      modelIdOverride?: string,
      keepResultWhileRunning = false,
      sampleCredit: string | null = null,
    ) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      return runAnalysisWithController(
        file,
        ctrl,
        modelIdOverride,
        keepResultWhileRunning,
        sampleCredit,
      );
    },
    [runAnalysisWithController],
  );

  const openFilePicker = () => {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
      fileInputRef.current.click();
    }
  };

  const handleRunSample = async (sample: SampleEntry) => {
    if (sample.id === "cloned" && cachedExample) {
      pushResultUrl();
      setSelectedModelId(cachedExample.result.model.id);
      setScreen({
        kind: "result",
        result: cachedExample.result,
        file: cachedExample.file,
        peaks: cachedExample.peaks,
        sampleCredit: cachedExample.credit,
      });
      return;
    }

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    pushResultUrl();
    setScreen({ kind: "analyzing", fileName: sample.label, uploadFraction: 0 });
    try {
      const sampleFile = await fetchSampleFile(sample, ctrl.signal);
      if (ctrl.signal.aborted) return;
      await runAnalysisWithController(sampleFile, ctrl, undefined, false, sample.credit);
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
    pushResultUrl();
    if (cachedExample) {
      setSelectedModelId(cachedExample.result.model.id);
      setScreen({
        kind: "result",
        result: cachedExample.result,
        file: cachedExample.file,
        peaks: cachedExample.peaks,
        sampleCredit: cachedExample.credit,
      });
      return;
    }

    setSelectedModelId(EXAMPLE_FALLBACK_RESULT.model.id);
    setScreen({
      kind: "result",
      result: EXAMPLE_FALLBACK_RESULT,
      file: null,
      peaks: EXAMPLE_FALLBACK_PEAKS,
      sampleCredit: EXAMPLE_FALLBACK_CREDIT,
    });
  };

  const exampleResult = cachedExample?.result ?? EXAMPLE_FALLBACK_RESULT;
  const examplePeaks = cachedExample?.peaks ?? EXAMPLE_FALLBACK_PEAKS;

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
            availableSamples={availableSamples}
            exampleResult={exampleResult}
            examplePeaks={examplePeaks}
            onPickFile={openFilePicker}
            onDropFile={(f) => void runAnalysis(f)}
            onRunSample={(sample) => void handleRunSample(sample)}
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
            sampleCredit={screen.sampleCredit}
            models={models}
            selectedModelId={selectedModelId || screen.result.model.id}
            reanalyzing={reanalyzing}
            onChangeModel={(nextModel) => {
              if (screen.file) {
                setSelectedModelId(nextModel);
                void runAnalysis(screen.file, nextModel, true, screen.sampleCredit);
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
