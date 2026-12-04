/* Check a recording: drop zone and public samples -> listening -> result (or an honest error).
   API flow kept from v1: GET /samples with credits, cancel in-flight requests, model switching, Back returns to the
   start, only a missing response says "unreachable", role="alert" on the error message only. */
import { useCallback, useEffect, useRef, useState } from "react";
import { Icon, PlayIcon } from "../components/Icon";
import { ResultCard, animateCard, toBars } from "../components/ResultCard";
import { ApiRequestError, analyzeRecording, fetchModels, fetchSampleFile, fetchSamples } from "../lib/api";
import { decodeWaveformPeaks } from "../lib/audio";
import { createListening } from "../lib/canvases";
import { LEVEL_WORDS } from "../lib/copy";
import { DEMO_ENVELOPE } from "../lib/demo";
import { REDUCED, gsap, ready, reveal, scrollToTarget } from "../lib/motion";
import type { AnalyzeResponse, AppErrorState, ModelOption, SampleEntry } from "../lib/types";

type Screen =
  | { kind: "idle" }
  | { kind: "listening"; name: string; sent: number }
  | { kind: "result"; result: AnalyzeResponse; file: File; bars: number[]; credit: string | null }
  | { kind: "error"; error: AppErrorState };

const UNREACHABLE = "Zigard isn't reachable right now. Try again in a minute.";
const SAMPLE_COPY: Record<string, { title: string; dot: string; round: boolean }> = {
  real: { title: "A real Hindi call", dot: "--real", round: true },
  cloned: { title: "An AI Hindi voice", dot: "--cloned", round: false },
};

function Listening({ name, sent, onCancel }: { name: string; sent: number; onCancel: () => void }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => { if (!cv.current) return; const l = createListening(cv.current, DEMO_ENVELOPE, () => {}); return l.stop; }, []);
  return (
    <section className="listening" aria-live="polite" style={{ display: "block" }}>
      <canvas ref={cv} aria-hidden="true" />
      <p>{sent < 1 ? `Sending ${name}: ${Math.round(sent * 100)}%` : "Listening in 4-second pieces"}</p>
      <button className="btn btn-sm btn-ghost" type="button" onClick={onCancel} style={{ marginTop: 18 }}>Cancel</button>
    </section>
  );
}

function Result({ screen, models, model, busy, onModel, onAgain }: { screen: Extract<Screen, { kind: "result" }>; models: ModelOption[]; model: string; busy: boolean; onModel: (id: string) => void; onAgain: () => void }) {
  const { result, file, bars, credit } = screen;
  const audio = useRef<HTMLAudioElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const segEnd = useRef<number | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [now, setNow] = useState(0);
  const [part, setPart] = useState<number | null>(null);
  const [playError, setPlayError] = useState<string | null>(null);

  useEffect(() => { const u = URL.createObjectURL(file); setUrl(u); return () => URL.revokeObjectURL(u); }, [file]);
  useEffect(() => { animateCard(cardRef.current, 0.15); setPlaying(false); setNow(0); setPart(null); segEnd.current = null; audio.current?.pause(); }, [result]);
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      const a = audio.current;
      if (!a) return;
      setNow(a.currentTime);
      if (segEnd.current !== null && a.currentTime >= segEnd.current) { a.pause(); segEnd.current = null; setPart(null); setPlaying(false); return; }
      if (!a.paused) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  const dur = () => { const a = audio.current; return a && Number.isFinite(a.duration) && a.duration > 0 ? a.duration : result.seconds; };
  const playFrom = (from: number, to: number | null, idx: number | null) => {
    const a = audio.current;
    if (!a) return;
    const go = () => {
      a.currentTime = Math.min(Math.max(0, from), Math.max(0, dur() - 0.05));
      segEnd.current = to;
      setPart(idx); setPlayError(null); setNow(a.currentTime);
      a.play().then(() => setPlaying(true), () => { setPlaying(false); setPart(null); setPlayError("Your browser couldn't play this audio format."); });
    };
    if (a.readyState >= 1) go(); else { a.addEventListener("loadedmetadata", go, { once: true }); a.load(); }
  };
  const stop = () => { audio.current?.pause(); segEnd.current = null; setPart(null); setPlaying(false); };
  const seek = (s: number) => { segEnd.current = null; setPart(null); setNow(s); const a = audio.current; if (a && a.readyState >= 1) a.currentTime = Math.min(Math.max(0, s), dur()); };
  const help = result.verdict !== "likely_real";
  const choices = models.length ? models : [result.model];

  return (
    <section className="result-view" style={{ display: "block" }}>
      {url && <audio ref={audio} src={url} preload="metadata" onEnded={() => { segEnd.current = null; setPart(null); setPlaying(false); }} />}
      <div className="toolbar">
        <button className="btn btn-sm btn-ghost" type="button" onClick={onAgain}>Check another recording</button>
        <label className="small model-pick">Model
          <select className="select" value={model || result.model.id} disabled={busy} onChange={(e) => onModel(e.target.value)}>
            {choices.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
          {busy && <span>Checking again</span>}
        </label>
      </div>
      <div className="result-grid">
        <div>
          <h1 className="sr-only">Result: {result.headline}</h1>
          <ResultCard ref={cardRef} result={result} bars={bars} currentTime={now} showPlayhead={playing || now > 0} onSeek={seek} />
          <div className="actions" style={{ marginTop: 18 }}>
            <button className="btn" type="button" onClick={() => (playing ? stop() : playFrom(now >= dur() - 0.08 ? 0 : now, null, null))}>
              <PlayIcon playing={playing} />{playing ? "Pause" : "Play recording"}
            </button>
          </div>
          {playError && <p className="small" style={{ marginTop: 10 }}>{playError}</p>}
          {credit && <p className="credit">Sample: {credit}</p>}
        </div>
        <aside>
          <div className="side">
            <h2 className="side-h">Where it sounded wrong</h2>
            {result.suspicious.length ? (
              <ul className="parts">
                {result.suspicious.map((s, i) => (
                  <li className="part" key={`${s.label}-${i}`}>
                    <span><b>{s.label}</b> {LEVEL_WORDS[s.level]}</span>
                    <button className="btn btn-sm btn-ghost" type="button" onClick={() => (playing && part === i ? stop() : playFrom(s.start_s, s.end_s, i))}>
                      {playing && part === i ? "Stop this part" : "Play this part"}
                    </button>
                  </li>
                ))}
              </ul>
            ) : <p className="small">Nothing in this recording sounded machine-made.</p>}
          </div>
          <div className="side">
            <h2 className="side-h">How far to trust this</h2>
            <ul>{result.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
          </div>
          {help && <p className="help-line"><b>Did this call ask for money?</b> Hang up and call back on a number you know. To report fraud, call <a href="tel:1930">1930</a> or visit <a href="https://cybercrime.gov.in" target="_blank" rel="noreferrer">cybercrime.gov.in</a>. Never share an OTP.</p>}
        </aside>
      </div>
    </section>
  );
}

export function Check() {
  const [screen, setScreen] = useState<Screen>({ kind: "idle" });
  const [samples, setSamples] = useState<SampleEntry[]>([]);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [model, setModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const view = useRef<HTMLDivElement>(null);
  const defaultModel = useRef("");

  useEffect(() => {
    const ctrl = new AbortController();
    fetchModels(ctrl.signal).then((list) => { if (!list.length) return; setModels(list); defaultModel.current = (list.find((m) => m.default) ?? list[0]).id; setModel((m) => m || defaultModel.current); }).catch(() => {});
    fetchSamples(ctrl.signal).then((list) => setSamples(list.filter((s) => s.available))).catch(() => {});
    if (location.hash === "#result") history.replaceState(null, "", location.pathname + location.search);
    return () => ctrl.abort();
  }, []);

  // each new screen slides in; reveals inside it run once
  useEffect(() => {
    if (view.current) {
      reveal(view.current);
      if (!REDUCED) gsap.fromTo(view.current, { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.7, ease: "expo.out" });
    }
    if (screen.kind !== "listening") scrollToTarget(0, { immediate: true });
  }, [screen.kind]);

  // samples arrive after the first reveal pass, so reveal them when they render
  useEffect(() => { if (view.current) reveal(view.current); }, [samples]);

  const toIdle = useCallback((pushUrl: boolean) => {
    abort.current?.abort();
    setBusy(false);
    setModel(defaultModel.current);
    setScreen({ kind: "idle" });
    if (pushUrl && location.hash === "#result") history.back();
  }, []);

  useEffect(() => {
    const onPop = () => { if (location.hash !== "#result") toIdle(false); };
    addEventListener("popstate", onPop);
    return () => removeEventListener("popstate", onPop);
  }, [toIdle]);

  const run = useCallback(async (getFile: (signal: AbortSignal) => Promise<File>, name: string, credit: string | null, modelId?: string, keepResult = false) => {
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    if (keepResult) setBusy(true);
    else {
      if (location.hash !== "#result") history.pushState(null, "", `${location.pathname}${location.search}#result`);
      setScreen({ kind: "listening", name, sent: 0 });
    }
    let file: File | null = null;
    try {
      file = await getFile(ctrl.signal);
      const peaks = decodeWaveformPeaks(file);
      const result = await analyzeRecording(file, modelId || model || undefined, (f) => { if (!keepResult && !ctrl.signal.aborted) setScreen({ kind: "listening", name, sent: f }); }, ctrl.signal);
      const bars = toBars(await peaks);
      if (ctrl.signal.aborted) return;
      setModel(result.model.id);
      setBusy(false);
      setScreen({ kind: "result", result, file, bars, credit });
    } catch (err) {
      if (ctrl.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) return;
      setBusy(false);
      const e = err instanceof ApiRequestError ? { code: err.code, message: err.message } : { code: "network" as const, message: UNREACHABLE };
      setScreen({ kind: "error", error: { ...e, file, modelId } });
    }
  }, [model]);

  const runFile = (f: File, modelId?: string, keep = false, credit: string | null = null) => run(async () => f, f.name, credit, modelId, keep);
  const runSample = useCallback((s: SampleEntry) => run((sig) => fetchSampleFile(s, sig), SAMPLE_COPY[s.id]?.title.toLowerCase() ?? s.label, s.credit), [run]);

  // ?sample=real|cloned opens straight into that sample's result
  const started = useRef(false);
  useEffect(() => {
    const want = new URLSearchParams(location.search).get("sample");
    const s = samples.find((x) => x.id === want);
    if (!s || started.current) return;
    started.current = true;
    void ready.then(() => runSample(s));
  }, [samples, runSample]);

  const pick = () => { if (fileInput.current) { fileInput.current.value = ""; fileInput.current.click(); } };
  const dropProps = {
    onDragEnter: (e: React.DragEvent) => { e.preventDefault(); setOver(true); },
    onDragOver: (e: React.DragEvent) => { e.preventDefault(); setOver(true); },
    onDragLeave: () => setOver(false),
    onDrop: (e: React.DragEvent) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) void runFile(f); },
  };

  return (
    <div className="app">
      <div className="wrap" ref={view} key={screen.kind}>
        <input ref={fileInput} type="file" className="sr-only" tabIndex={-1} aria-hidden="true" accept="audio/*,.mp3,.m4a,.wav,.ogg,.flac,.aac,.webm" onChange={(e) => { const f = e.target.files?.[0]; if (f) void runFile(f); }} />

        {(screen.kind === "idle" || screen.kind === "error") && (
          <section>
            <div className={`drop${over ? " over" : ""}`} {...dropProps}>
              <div>
                <h1 className="h2" data-reveal>{screen.kind === "error" ? "That didn't work" : "Check a call recording"}</h1>
                {screen.kind === "error" ? (
                  <p className="lede err-msg" role="alert" style={{ marginTop: 14 }}>{screen.error.message}</p>
                ) : (
                  <>
                    <p className="hindi-line" lang="hi" data-reveal data-delay=".08" style={{ fontSize: 24 }}>रिकॉर्डिंग यहाँ डालें</p>
                    <p className="lede" data-reveal data-delay=".14" style={{ marginTop: 14 }}>Drop a file here, or choose one. MP3, M4A, WAV or OGG, up to 10 minutes. It is checked, then deleted.</p>
                  </>
                )}
              </div>
              <div className="drop-actions" data-reveal="pop" data-delay=".2">
                {screen.kind === "error" && screen.error.file && (
                  <button className="btn btn-lg" type="button" onClick={() => { const f = screen.error.file!; void runFile(f, screen.error.modelId); }}>Try again</button>
                )}
                <button className="btn btn-lg btn-accent" type="button" data-magnetic onClick={pick}><Icon name="upload" />{screen.kind === "error" ? "Choose another" : "Choose a recording"}</button>
              </div>
            </div>
            {samples.length > 0 && (
              <>
                <p className="small" style={{ marginTop: 28 }} data-reveal>No recording to hand? Try one of these public clips.</p>
                <div className="samples">
                  {samples.map((s, i) => {
                    const c = SAMPLE_COPY[s.id] ?? { title: s.label, dot: "--ink-3", round: true };
                    return (
                      <button key={s.id} className="sample" type="button" data-reveal data-delay={(0.05 + i * 0.07).toFixed(2)} onClick={() => void runSample(s)}>
                        <span className="ic" aria-hidden="true"><i style={{ background: `var(${c.dot})`, borderRadius: c.round ? "50%" : 3 }} /></span>
                        <span><b>{c.title}</b><span>{s.credit}</span></span>
                        <Icon name="chevron" />
                      </button>
                    );
                  })}
                </div>
              </>
            )}
          </section>
        )}

        {screen.kind === "listening" && <Listening name={screen.name} sent={screen.sent} onCancel={() => toIdle(true)} />}
        {screen.kind === "result" && (
          <Result screen={screen} models={models} model={model} busy={busy} onAgain={() => toIdle(true)}
            onModel={(id) => { setModel(id); void runFile(screen.file, id, true, screen.credit); }} />
        )}
      </div>
    </div>
  );
}
