import { useEffect, useRef, useState } from "react";
import { Icon, PlayIcon } from "../components/Icon";
import { ResultCard, animateCard } from "../components/ResultCard";
import { ApiRequestError, analyzeRecording } from "../lib/api";
import { formatClock } from "../lib/audio";
import { LEVEL_WORDS } from "../lib/copy";
import { REDUCED, gsap, headline, onReady, scrollToTarget } from "../lib/motion";
import { createRecorder, type Phase, type Recorder, type Recording } from "../lib/recorder";
import { createLiveWords, type WordsLang } from "../lib/speech";
import type { AnalyzeResponse } from "../lib/types";

const STATUS: Record<Phase, string> = {
  idle: "Tap the microphone and speak for 10 to 30 seconds",
  recording: "Recording. Tap again to stop.",
  processing: "Saving your recording",
  recorded: "Recorded. Play it, download it, or check it.",
  checking: "Zigard is listening to your recording",
  done: "Checked. Your answer is below.",
};

export function Voice() {
  const h1 = useRef<HTMLHeadingElement>(null);
  const card = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const wordsEl = useRef<HTMLDivElement>(null);
  const after = useRef<HTMLDivElement>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const out = useRef<HTMLElement>(null);
  const resultCard = useRef<HTMLDivElement>(null);
  const recorder = useRef<Recorder | null>(null);
  const words = useRef<ReturnType<typeof createLiveWords> | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [time, setTime] = useState(0);
  const [error, setError] = useState("");
  const [recording, setRecording] = useState<Recording | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [playing, setPlaying] = useState(false);
  const [lang, setLang] = useState<WordsLang>("hindi");
  useEffect(() => { try { if (localStorage.getItem("zigard-words") === "english") setLang("english"); } catch { /* private mode */ } }, []);
  const langRef = useRef(lang);
  langRef.current = lang;

  useEffect(() => {
    words.current = createLiveWords(wordsEl.current!, () => recorder.current?.phase === "recording");
    const r = createRecorder(card.current!, cv.current!, {
      onPhase: setPhase,
      onTime: (s) => setTime(s),
      onError: setError,
      onRecorded: (rec) => { setRecording(rec); words.current?.stop(); },
      onStart: () => { setTime(0); void words.current?.start(langRef.current); },
    });
    recorder.current = r;
    const off = onReady(() => headline(h1.current, 0.1));
    return () => { off(); r.destroy(); words.current?.stop(); };
  }, []);

  useEffect(() => {
    if (phase === "recorded" && !REDUCED && after.current) gsap.fromTo(after.current.children, { y: 16, opacity: 0, scale: 0.94 }, { y: 0, opacity: 1, scale: 1, stagger: 0.06, duration: 0.6, ease: "back.out(1.7)" });
  }, [phase]);

  const toggle = () => {
    const r = recorder.current;
    if (!r) return;
    if (r.phase === "recording") { r.stop(); words.current?.stop(); return; }
    if (r.phase === "processing" || r.phase === "checking") return;
    setError(""); setResult(null); setRecording(null); r.setResult(null);
    void r.start();
  };
  const check = async () => {
    const r = recorder.current;
    if (!r || !recording) return;
    setError("");
    r.setPhase("checking");
    try {
      const res = await analyzeRecording(new File([recording.wav], "my-voice.wav", { type: "audio/wav" }), undefined);
      r.setResult(res);
      setResult(res);
      r.setPhase("done");
      requestAnimationFrame(() => { if (out.current) scrollToTarget(out.current, { offset: -90 }); animateCard(resultCard.current, 0.5); });
    } catch (e) {
      r.setPhase("recorded");
      setError(e instanceof ApiRequestError && !e.isNetworkError ? e.message : "Zigard's service isn't reachable right now. Your recording is still here: download it or try again.");
    }
  };
  const again = () => { recorder.current?.reset(); words.current?.clear(); setRecording(null); setResult(null); setError(""); setTime(0); };
  const pickLang = (l: WordsLang) => { setLang(l); try { localStorage.setItem("zigard-words", l); } catch { /* private mode */ } };
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  const showAfter = phase === "recorded" || phase === "checking" || phase === "done";

  return (
    <>
      <section className="page-hero" style={{ paddingBottom: 40 }}>
        <div className="wrap split">
          <div>
            <span className="kicker" data-reveal="pop"><i />Try your voice</span>
            <h1 className="display" ref={h1} style={{ marginTop: 24 }}>
              <span className="ln"><span>Record yourself.</span></span><span className="ln"><span>See what Zigard</span></span><span className="ln"><span>hears.</span></span>
            </h1>
          </div>
          <div>
            <p className="lede" data-reveal data-delay=".35">Speak for a few seconds and watch your voice turn into characters. Keep the recording, or send it to Zigard and get the same plain answer a call would get.</p>
            <p className="small privacy" data-reveal data-delay=".45"><Icon name="lock" size={16} />Your recording stays on this device until you choose to check it. Checked recordings are deleted.</p>
          </div>
        </div>
      </section>

      <section className="wrap" style={{ paddingBottom: 40 }}>
        <div className="rec" ref={card} data-reveal="zoom">
          <canvas ref={cv} aria-hidden="true" />
          <div className="rec-words" ref={wordsEl} aria-hidden="true" />
          <div className="rec-top">
            <span className="rec-label">Your recording</span>
            <span className="words-lang" role="group" aria-label="Language for the live words">
              <button type="button" lang="hi" aria-pressed={lang === "hindi"} onClick={() => pickLang("hindi")}>हिंदी</button>
              <button type="button" aria-pressed={lang === "english"} onClick={() => pickLang("english")}>English</button>
            </span>
            <span className="rec-time" aria-label={`Recorded ${formatClock(time)}`}>{formatClock(Math.floor(time))}</span>
          </div>
          <div className="rec-bottom">
            <p className="rec-status" aria-live="polite">{STATUS[phase]}</p>
            <button className="mic" type="button" onClick={toggle} disabled={phase === "processing" || phase === "checking"} aria-label={phase === "recording" ? "Stop recording" : "Start recording"}>
              <Icon name="mic" />
              <span className="i-stop" />
            </button>
          </div>
        </div>
        <p className="rec-err" role="alert">{error}</p>
        {showAfter && recording && (
          <div className="after" ref={after}>
            <audio ref={audio} src={recording.url} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} hidden />
            <button className="btn" type="button" onClick={() => (audio.current?.paused ? void audio.current.play() : audio.current?.pause())}><PlayIcon playing={playing} />{playing ? "Pause" : "Play"}</button>
            <a className="btn btn-ghost" href={recording.url} download={`my-voice-${stamp}.wav`}><Icon name="download" />Download (WAV)</a>
            <button className="btn btn-accent" type="button" data-magnetic onClick={() => void check()} disabled={phase === "checking"}><Icon name="pulse" />{phase === "checking" ? "Checking" : phase === "done" ? "Check again" : "Check this recording"}</button>
            <button className="btn btn-ghost" type="button" onClick={again}>Record again</button>
          </div>
        )}
      </section>

      {result && recording && (
        <section className="wrap" ref={out} style={{ paddingBottom: 60 }}>
          <div className="result-grid">
            <div><h2 className="sr-only">Your result</h2><ResultCard ref={resultCard} result={result} bars={recording.peaks} /></div>
            <aside>
              <div className="side">
                <h3 className="side-h">Where it sounded wrong</h3>
                {result.suspicious.length ? (
                  <ul className="parts">{result.suspicious.map((s, i) => <li className="part" key={i}><span><b>{s.label}</b> {LEVEL_WORDS[s.level]}</span></li>)}</ul>
                ) : <p className="small">Nothing in your recording sounded machine-made.</p>}
              </div>
              <div className="side">
                <h3 className="side-h">How far to trust this</h3>
                <ul>{result.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
                <p className="small" style={{ marginTop: 10 }}>Recorded in a browser. Browser recordings come back "can't tell" more often than phone calls.</p>
              </div>
            </aside>
          </div>
        </section>
      )}

      <section className="section" style={{ paddingTop: 40 }}>
        <div className="wrap">
          <h2 className="h2" data-reveal>For the clearest answer</h2>
          <div className="facts">
            <div className="fact" data-reveal><h3 className="fact-h">Speak Hindi for 10 seconds or more</h3><p>Zigard has learned Hindi. Try: <span lang="hi">"आज मौसम बहुत अच्छा है, शाम को हम पार्क में टहलने जाएंगे।"</span></p></div>
            <div className="fact" data-reveal data-delay=".08"><h3 className="fact-h">Find a quiet room</h3><p>Background noise and the browser's own noise filters can push a real voice towards "can't tell". We switch those filters off while you record.</p></div>
            <div className="fact" data-reveal data-delay=".16"><h3 className="fact-h">It's a check, not a score</h3><p>Zigard says whether a recording sounds real or cloned. It can't tell you how easy your voice would be to clone.</p></div>
          </div>
        </div>
      </section>
    </>
  );
}
