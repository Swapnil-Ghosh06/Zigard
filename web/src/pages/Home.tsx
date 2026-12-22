import { useEffect, useRef, useState } from "react";
import { Icon } from "../components/Icon";
import { ResultCard, animateCard, toBars } from "../components/ResultCard";
import { Orb } from "../components/Orb";
import type { OrbState } from "../gl/orb";
import { analyzeRecording, fetchSampleFile, fetchSamples } from "../lib/api";
import { decodeWaveformPeaks } from "../lib/audio";
import { createScan } from "../lib/canvases";
import { EXAMPLE_FALLBACK_CREDIT, EXAMPLE_FALLBACK_PEAKS, EXAMPLE_FALLBACK_RESULT } from "../lib/copy";
import { DEMO_CLONED } from "../lib/demo";
import { REDUCED, ScrollTrigger, countUp, gsap, headline, onReady } from "../lib/motion";
import type { AnalyzeResponse } from "../lib/types";

const DATASETS = ["IndicVoices", "Kathbath", "FLEURS", "Lahaja", "IndicSynth", "MLAAD", "Svarah", "Indic Parler-TTS"];

/** The example result is the API's own cloned sample, analysed live; a stored copy shows until it arrives or if the API is down. */
function useLiveExample(trigger: React.RefObject<HTMLElement | null>) {
  const [ex, setEx] = useState<{ result: AnalyzeResponse; bars: number[]; credit: string }>({ result: EXAMPLE_FALLBACK_RESULT, bars: toBars(EXAMPLE_FALLBACK_PEAKS), credit: EXAMPLE_FALLBACK_CREDIT });
  useEffect(() => {
    const el = trigger.current;
    if (!el) return;
    const ctrl = new AbortController();
    const io = new IntersectionObserver(async ([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      try {
        const sample = (await fetchSamples(ctrl.signal)).find((s) => s.id === "cloned" && s.available);
        if (!sample) return;
        const file = await fetchSampleFile(sample, ctrl.signal);
        const [peaks, result] = await Promise.all([decodeWaveformPeaks(file), analyzeRecording(file, undefined, undefined, ctrl.signal)]);
        if (!ctrl.signal.aborted) setEx({ result, bars: peaks ? toBars(peaks) : toBars(EXAMPLE_FALLBACK_PEAKS), credit: sample.credit });
      } catch { /* keep the stored copy */ }
    }, { rootMargin: "400px" });
    io.observe(el);
    return () => { io.disconnect(); ctrl.abort(); };
  }, [trigger]);
  return ex;
}

export function Home() {
  const h1 = useRef<HTMLHeadingElement>(null);
  // the orb is created once the page is idle, which can be before or after the page's motion starts
  const orbArrived = useRef<(o: OrbState) => void>(() => {});
  // made once: a new Promise per render would re-point orbArrived at a promise nobody awaits (StrictMode renders twice)
  const orbWaiting = useRef<Promise<OrbState> | null>(null);
  if (!orbWaiting.current) orbWaiting.current = new Promise((r) => (orbArrived.current = r));
  const preview = useRef<HTMLDivElement>(null);
  const card = useRef<HTMLDivElement>(null);
  const steps = useRef<HTMLDivElement>(null);
  const nums = useRef<HTMLDivElement>(null);
  const example = useLiveExample(preview);

  useEffect(() => {
    const scans = [...(steps.current?.querySelectorAll("canvas") ?? [])].map((cv, i) => {
      const s = createScan(cv, DEMO_CLONED.peaks.slice(0, 120));
      s.heard = i === 0 ? 0 : i === 1 ? 0.45 : 1;
      s.draw();
      return s;
    });
    const off = onReady((ctx, alive) => {
      headline(h1.current, 0.15);
      nums.current?.querySelectorAll<HTMLElement>("[data-count]").forEach((el) => countUp(el, Number(el.dataset.count)));
      if (REDUCED) return;
      gsap.from(".hero .chip, .hero .drag-hint", { opacity: 0, y: 10, stagger: 0.08, duration: 0.7, ease: "back.out(2)", delay: 1.1 });
      void orbWaiting.current!.then((o) => { if (alive()) ctx.add(() => {
        gsap.to(o, { intro: 1, duration: 2.2, ease: "power2.out", delay: 0.2 });
        gsap.to(o, { out: 1, ease: "power1.in", scrollTrigger: { trigger: ".hero", start: "20% top", end: "75% top", scrub: true } });
      }); });
      gsap.fromTo(".hero .orb-stage", { scale: 0.94 }, { scale: 1, duration: 2.2, ease: "expo.out", delay: 0.35 });
      gsap.fromTo(".hero .chip, .hero .drag-hint", { opacity: 1 }, { opacity: 0, immediateRender: false, ease: "none", scrollTrigger: { trigger: ".hero", start: "20% top", end: "50% top", scrub: true } });
      gsap.to(".hero .orb-stage", { yPercent: 12, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
      if (card.current) {
        gsap.fromTo(card.current, { rotateX: 16, rotateY: -14, scale: 0.86, y: 60 }, { rotateX: 0, rotateY: 0, scale: 1, y: 0, ease: "none", scrollTrigger: { trigger: preview.current, start: "top bottom", end: "center 55%", scrub: true } });
        ScrollTrigger.create({ trigger: preview.current, start: "top 70%", once: true, onEnter: () => animateCard(card.current) });
      }
      const s2 = scans[1];
      if (s2) gsap.fromTo(s2, { heard: 0 }, { heard: 1, duration: 3, ease: "none", repeat: -1, repeatDelay: 0.6, onUpdate: s2.draw });
    });
    return () => { off(); scans.forEach((s) => s.destroy()); };
  }, []);

  return (
    <>
      <section className="hero">
        <div className="wrap hero-grid">
          <div>
            <span className="kicker" data-reveal="pop"><i />Built for Hindi phone calls</span>
            <h1 className="display" ref={h1} style={{ marginTop: 26 }}>
              <span className="ln"><span>Was that voice</span></span>
              <span className="ln"><span>on the call real?</span></span>
            </h1>
            <p className="hindi-line" lang="hi">कॉल पर वह आवाज़ असली थी?</p>
            <p className="lede">Upload a call recording. Zigard listens for the marks AI voice cloning leaves and tells you, in plain words, what it heard and where.</p>
            <div className="actions">
              <a className="btn btn-lg btn-accent" href="/check/" data-magnetic data-reveal="pop" data-delay=".7"><Icon name="upload" />Check a recording</a>
              <a className="btn btn-lg btn-ghost" href="/how/" data-reveal="pop" data-delay=".78">See how it works</a>
            </div>
            <p className="small" data-reveal data-delay=".9"><Icon name="lock" />Your recording is checked, then deleted. Nothing is stored.</p>
          </div>
          <div className="orb-wrap">
            <Orb reveal={REDUCED ? 1 : 0} onReady={(o) => orbArrived.current(o)} />
          </div>
        </div>
      </section>

      <div className="strip" aria-label="Public datasets Zigard is built on">
        <div className="strip-row">
          <span className="strip-label">Built on public Indian speech data</span>
          <div className="marquee" aria-hidden="true">
            <div className="marquee-in">{[...DATASETS, ...DATASETS].map((d, i) => <span key={i}>{d}</span>)}</div>
          </div>
          <span className="sr-only">{DATASETS.join(", ")}</span>
        </div>
      </div>

      <section className="section">
        <div className="wrap split">
          <div className="product-copy">
            <h2 className="h2" data-reveal>One plain answer, and where it heard it.</h2>
            <p className="lede" data-reveal style={{ marginTop: 18 }}>No scores to interpret. Zigard tells you what it thinks, shows the parts that sounded wrong on the recording, and says how far to trust it.</p>
            <ul>
              <li data-reveal><Icon name="check" /><div><b>Sounds real, can't tell, or sounds cloned</b><span>In English and Hindi, never a raw score.</span></div></li>
              <li data-reveal><Icon name="pulse" /><div><b>Where it sounded wrong</b><span>The call strip marks each 4-second piece, so you can replay the exact part.</span></div></li>
              <li data-reveal><Icon name="info" /><div><b>How far to trust it</b><span>Honest notes when a recording is short, noisy, or not in Hindi.</span></div></li>
            </ul>
          </div>
          <div className="tilt" ref={preview}>
            <ResultCard ref={card} result={example.result} bars={example.bars} />
            <p className="credit">{example.credit}</p>
          </div>
        </div>
      </section>

      <section className="section" style={{ paddingTop: 20 }}>
        <div className="wrap">
          <h2 className="h2" data-reveal>It listens the way a fraud analyst replays a call.</h2>
          <div className="steps3" ref={steps}>
            <div className="step3" data-reveal><span className="num">01</span><p className="h3">A call comes in</p><p>Save the recording or the voice note from WhatsApp.</p><canvas aria-hidden="true" /></div>
            <div className="step3" data-reveal data-delay=".08"><span className="num">02</span><p className="h3">It listens in 4-second pieces</p><p>Every piece is checked on its own for the marks cloning leaves.</p><canvas aria-hidden="true" /></div>
            <div className="step3" data-reveal data-delay=".16"><span className="num">03</span><p className="h3">You get one plain answer</p><p>Sounds real, can't tell, or sounds cloned, and the parts that sounded wrong.</p><canvas aria-hidden="true" /></div>
          </div>
          <div className="actions"><a className="btn btn-ghost" href="/how/">See the whole process</a></div>
        </div>
      </section>

      <section className="section" style={{ paddingTop: 20 }}>
        <div className="wrap">
          <h2 className="h2" data-reveal>Tested on phone calls, not studio audio.</h2>
          <div className="nums" ref={nums}>
            <div className="num-card" data-reveal><p className="num-big"><span data-count="70">70</span> of 70</p><p>cloned Hindi phone calls caught in our tests.</p></div>
            <div className="num-card" data-reveal data-delay=".08"><p className="num-big">0 of 20</p><p>real Hindi calls wrongly flagged as cloned.</p></div>
            <div className="num-card" data-reveal data-delay=".16"><p className="num-big">1 in <span data-count="5">5</span></p><p>real English recordings come back "can't tell". It has only learned Hindi so far.</p></div>
          </div>
          <p className="small" style={{ marginTop: 16 }}>Small research tests with Zigard 2, our internal model (not released). Not a promise about any real call.</p>
          <div className="actions"><a className="btn btn-ghost" href="/results/">Read the results and limits</a></div>
        </div>
      </section>

      <section className="section" style={{ paddingTop: 0 }}>
        <div className="panel-ink" data-reveal="zoom">
          <div className="split" style={{ maxWidth: 1100, margin: "auto" }}>
            <div>
              <h2 className="h2">For banks and call centres</h2>
              <p className="lede" style={{ marginTop: 18 }}>Send recordings to the Zigard service and get the same plain answer back, with the time ranges that sounded wrong.</p>
              <div className="actions"><a className="btn" href="/teams/">See the API</a><a className="btn btn-ghost" href="/teams/#pilot">Run a pilot</a></div>
            </div>
            <pre className="code" aria-label="Example request and response"><span className="k">$</span>{` curl -F file=@call.m4a https://zigard.example/analyze

{
  "verdict": "likely_cloned",
  "headline": "Sounds like a cloned voice",
  "suspicious": [
    { "label": "0:00-0:09", "level": "cloned" }
  ]
}`}</pre>
          </div>
        </div>
      </section>
    </>
  );
}
