import { useEffect, useRef } from "react";
import { createScan } from "../lib/canvases";
import { DEMO_CLONED, DEMO_REAL } from "../lib/demo";
import { REDUCED, countUp, gsap, headline, onReady } from "../lib/motion";

/* F22 (docs/superpowers/plans/2026-12-03-zigard-f22-real-world-recordings.md), model v2: real people only. */
const ROWS: Array<[string, number, number]> = [
  ["Hindi, uploaded as is", 2.2, 6.5], ["Hindi, MP3 at 48 kHz", 2.0, 7.0], ["Hindi, phone memo (AAC)", 1.5, 8.1],
  ["Hindi, automatic gain", 2.2, 6.9], ["Hindi, noise suppression", 4.1, 10.0], ["Hindi, browser recorder", 3.6, 9.6],
  ["English, uploaded as is", 3.5, 18.2], ["English, over a phone line", 3.5, 15.0], ["English, one-minute calls", 2.0, 14.0],
];
const SOURCES: Array<[string, string, string]> = [
  ["IndicVoices", "Real Hindi speakers (AI4Bharat)", "CC BY 4.0"],
  ["Kathbath", "Real Hindi read speech (AI4Bharat)", "CC BY 4.0"],
  ["FLEURS", "Real Hindi read speech (Google)", "CC BY 4.0"],
  ["Lahaja", "Real Hindi, many accents (AI4Bharat), test only", "Being confirmed"],
  ["Svarah", "Real Indian English, test only", "CC BY 4.0"],
  ["IndicSynth", "AI-generated Hindi voices", "CC BY-NC 4.0"],
  ["MLAAD", "AI-generated speech from many tools", "CC BY-NC 4.0"],
  ["Indic Parler-TTS, OpenVoice, Chatterbox", "Voices we generated for training and tests", "Apache-2.0 / MIT"],
];

function Bar({ v, colour }: { v: number; colour: string }) {
  return (
    <div className="bar-cell">
      <span>{v.toFixed(1)}%</span>
      <div className="bar" aria-hidden="true"><i style={{ width: `${Math.min(100, v * 4)}%`, background: `var(${colour})` }} /></div>
    </div>
  );
}

export function Results() {
  const h1 = useRef<HTMLHeadingElement>(null);
  const top = useRef<HTMLCanvasElement>(null);
  const bot = useRef<HTMLCanvasElement>(null);
  const nums = useRef<HTMLDivElement>(null);
  const rows = useRef<HTMLTableSectionElement>(null);

  useEffect(() => {
    const a = createScan(top.current!, DEMO_REAL.peaks, { idle: "rgba(237,237,234,.25)", heardColour: "#3FD08A" });
    const b = createScan(bot.current!, DEMO_CLONED.peaks, { idle: "rgba(237,237,234,.25)", heardColour: "#FF5C47" });
    const off = onReady(() => {
      headline(h1.current, 0.1);
      nums.current?.querySelectorAll<HTMLElement>("[data-count]").forEach((el) => countUp(el, Number(el.dataset.count)));
      if (REDUCED) { a.heard = b.heard = 1; a.draw(); b.draw(); return; }
      gsap.fromTo([a, b], { heard: 0 }, { heard: 1, duration: 5, ease: "none", repeat: -1, repeatDelay: 1, onUpdate: () => { a.draw(); b.draw(); } });
      gsap.from(rows.current!.querySelectorAll(".bar i"), { scaleX: 0, transformOrigin: "left", duration: 1.1, ease: "expo.out", stagger: 0.03, scrollTrigger: { trigger: rows.current, start: "top 80%", once: true } });
    });
    return () => { off(); a.destroy(); b.destroy(); };
  }, []);

  return (
    <>
      <section className="page-hero">
        <div className="wrap split">
          <div>
            <span className="kicker" data-reveal="pop"><i />Results and limits</span>
            <h1 className="display" ref={h1} style={{ marginTop: 24 }}>
              <span className="ln"><span>What it gets right,</span></span><span className="ln"><span>and where it</span></span><span className="ln"><span>struggles.</span></span>
            </h1>
            <p className="lede" data-reveal data-delay=".4" style={{ marginTop: 24 }}>Every number here comes from public recordings the model never trained on. We publish the weak spots next to the strong ones.</p>
          </div>
          <div className="screen-card pair" data-reveal="zoom" data-delay=".2">
            <canvas ref={top} className="pair-top" aria-hidden="true" />
            <canvas ref={bot} className="pair-bot" aria-hidden="true" />
            <span className="screen-label"><i />Real voice above, cloned voice below, as Zigard heard them</span>
          </div>
        </div>
      </section>

      <section className="section-tight">
        <div className="wrap">
          <div className="nums" ref={nums} style={{ marginTop: 0 }}>
            <div className="num-card" data-reveal><p className="num-big"><span data-count="70">70</span> of 70</p><p>cloned Hindi phone calls caught.</p></div>
            <div className="num-card" data-reveal data-delay=".08"><p className="num-big">0 of 20</p><p>real Hindi phone calls wrongly flagged.</p></div>
            <div className="num-card" data-reveal data-delay=".16"><p className="num-big">3 to 5</p><p>mistakes per 100 clips on cloning tools it never trained on, depending on the phone line.</p></div>
          </div>
          <p className="small" style={{ marginTop: 16 }}>Calls: 90 one-minute simulated phone calls (20 real). With only 20 real calls, the true false-alarm rate could still be up to about 14 %. Model: Zigard 2, our internal research model (not released).</p>
        </div>
      </section>

      <section className="section">
        <div className="wrap">
          <h2 className="h2" data-reveal>Real voices in everyday conditions</h2>
          <p className="lede" data-reveal style={{ marginTop: 14 }}>How often a real person's recording is wrongly called cloned, or comes back "can't tell".</p>
          <table className="table" data-reveal>
            <thead><tr><th scope="col">Recording</th><th scope="col">Called cloned</th><th scope="col">Can't tell</th></tr></thead>
            <tbody ref={rows}>
              {ROWS.map(([n, c, u]) => <tr key={n}><th scope="row">{n}</th><td><Bar v={c} colour="--cloned" /></td><td><Bar v={u} colour="--unsure" /></td></tr>)}
            </tbody>
          </table>
          <p className="small" style={{ marginTop: 16 }}>Hindi: 800 real test clips with simulated recording conditions. English: 400 Svarah clips (Indian English). Model: Zigard 2, our internal research model (not released).</p>
        </div>
      </section>

      <section className="section" id="data" style={{ paddingTop: 20 }}>
        <div className="wrap">
          <h2 className="h2" data-reveal>Built on public data only</h2>
          <p className="lede" data-reveal style={{ marginTop: 14 }}>No private calls and no self-recorded audio. Each source and its licence is recorded in the project.</p>
          <table className="table" data-reveal>
            <thead><tr><th scope="col">Source</th><th scope="col">What it is</th><th scope="col">Licence</th></tr></thead>
            <tbody>{SOURCES.map(([s, w, l]) => <tr key={s}><th scope="row">{s}</th><td>{w}</td><td>{l}</td></tr>)}</tbody>
          </table>
          <div className="actions"><a className="btn btn-lg btn-accent" href="/check/" data-magnetic>Check a recording</a></div>
        </div>
      </section>
    </>
  );
}
