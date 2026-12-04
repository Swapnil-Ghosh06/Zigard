import { useEffect, useRef, useState } from "react";
import { ResultCard, toBars } from "../components/ResultCard";
import { createScan } from "../lib/canvases";
import { DEMO_CLONED, DEMO_REAL } from "../lib/demo";
import { REDUCED, ScrollTrigger, gsap, headline, onReady } from "../lib/motion";

const STEPS = [
  ["A call comes in", "You save the recording, or the voice note someone sent."],
  ["Zigard listens in 4-second pieces", "Each piece is checked on its own, the way an analyst replays a call."],
  ["You get one plain answer", "Sounds real, can't tell, or sounds cloned, and the parts that sounded wrong."],
];

export function How() {
  const h1 = useRef<HTMLHeadingElement>(null);
  const heroScan = useRef<HTMLCanvasElement>(null);
  const story = useRef<HTMLElement>(null);
  const device = useRef<HTMLDivElement>(null);
  const scanCv = useRef<HTMLCanvasElement>(null);
  const win = useRef<HTMLDivElement>(null);
  const card = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState(REDUCED ? -1 : 0);
  const [heroLabel, setHeroLabel] = useState("Listening to 0:00 to 0:04");
  const [winLabel, setWinLabel] = useState("0:00 to 0:04");

  useEffect(() => {
    const hs = createScan(heroScan.current!, DEMO_REAL.peaks, { idle: "rgba(237,237,234,.28)", heardColour: "#3FD08A" });
    const scan = createScan(scanCv.current!, DEMO_CLONED.peaks);
    const off = onReady(() => {
      headline(h1.current, 0.1);
      if (REDUCED) {
        hs.heard = 1; hs.draw(); setHeroLabel("Sounds like a real person");
        scan.heard = 1; scan.draw();
        gsap.set(card.current, { opacity: 1 });
        return;
      }
      gsap.fromTo(hs, { heard: 0 }, {
        heard: 1, duration: 6, ease: "none", repeat: -1, repeatDelay: 0.8,
        onUpdate: () => { hs.draw(); const s0 = Math.min(12, Math.floor((hs.heard * 14.5) / 4) * 4); setHeroLabel(hs.heard < 0.999 ? `Listening to 0:${String(s0).padStart(2, "0")} to 0:${String(Math.min(15, s0 + 4)).padStart(2, "0")}` : "Sounds like a real person"); },
      });
      const small = innerWidth <= 960;
      const tl = gsap.timeline({ paused: small, defaults: { ease: "none" } })
        .call(() => { setStep(0); device.current?.classList.add("ringing"); }, undefined, 0)
        .fromTo(device.current, { scale: 0.9, rotate: -1.5 }, { scale: 1, rotate: 0, duration: 0.8, ease: "power2.out" }, 0)
        .call(() => { setStep(1); device.current?.classList.remove("ringing"); }, undefined, 1)
        .to(win.current, { opacity: 1, duration: 0.15 }, 1)
        .to(scan, { heard: 0.447, duration: 0.5, onUpdate: scan.draw }, 1.05)
        .to(win.current, { xPercent: 100, duration: 0.25, ease: "back.out(1.6)" }, 1.6).call(() => setWinLabel("0:04 to 0:08"), undefined, 1.6)
        .to(scan, { heard: 0.894, duration: 0.5, onUpdate: scan.draw }, 1.7)
        .to(win.current, { xPercent: 123.75, duration: 0.25, ease: "back.out(1.6)" }, 2.25).call(() => setWinLabel("0:05 to 0:09"), undefined, 2.25)
        .to(scan, { heard: 1, duration: 0.3, onUpdate: scan.draw }, 2.35)
        .to(win.current, { opacity: 0, duration: 0.12 }, 2.7)
        .call(() => setStep(2), undefined, 2.8)
        .fromTo(card.current, { opacity: 0, y: 40, scale: 0.92 }, { opacity: 1, y: 0, scale: 1, duration: 0.4, ease: "back.out(1.6)" }, 2.8)
        .to({}, { duration: 0.6 });
      if (small) ScrollTrigger.create({ trigger: device.current, start: "top 70%", once: true, onEnter: () => { tl.timeScale(1.2).play(); } });
      else ScrollTrigger.create({ trigger: story.current, start: "top top", end: "+=220%", pin: true, scrub: 1, animation: tl });
    });
    return () => { off(); hs.destroy(); scan.destroy(); };
  }, []);

  return (
    <>
      <section className="page-hero">
        <div className="wrap split">
          <div>
            <span className="kicker" data-reveal="pop"><i />How it works</span>
            <h1 className="display" ref={h1} style={{ marginTop: 24 }}>
              <span className="ln"><span>A call, heard</span></span><span className="ln"><span>four seconds</span></span><span className="ln"><span>at a time.</span></span>
            </h1>
            <p className="lede" data-reveal data-delay=".4" style={{ marginTop: 24 }}>Scroll to follow one recording from the moment it arrives to the answer you get.</p>
          </div>
          <div className="screen-card" data-reveal="zoom" data-delay=".2">
            <canvas ref={heroScan} aria-hidden="true" />
            <span className="screen-label" aria-hidden="true"><i />{heroLabel}</span>
          </div>
        </div>
      </section>

      <section className="story" ref={story}>
        <div className="wrap story-in">
          <div>
            <h2 className="h2">What happens to your recording</h2>
            <ol className="story-steps">
              {STEPS.map(([b, s], i) => <li key={i} className={step === -1 || step === i ? "on" : ""}><span className="num">0{i + 1}</span><b>{b}</b><span>{s}</span></li>)}
            </ol>
          </div>
          <div className="device" ref={device} aria-label="An example call: a cloned voice asking for money, checked four seconds at a time" role="img">
            <div className="callrow"><span className="ring" /><div><b>Incoming call</b><span>+91 98XXX X4821</span></div></div>
            <p className="quote">"Papa, it's me. I need money right now, please send it."<span lang="hi">"पापा, मैं हूँ। अभी पैसे चाहिए, प्लीज़ भेज दो।"</span></p>
            <div className="scan"><canvas ref={scanCv} aria-hidden="true" /><div className="win" ref={win}><span>{winLabel}</span></div></div>
            <div className="device-result" ref={card} style={{ opacity: 0 }}>
              <ResultCard result={DEMO_CLONED.result} bars={toBars(DEMO_CLONED.peaks)} compact />
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="wrap">
          <h2 className="h2" data-reveal>What it listens for, and what it can't do</h2>
          <div className="facts">
            <div className="fact" data-reveal><h3 className="fact-h">The marks cloning leaves</h3><p>AI voice tools leave traces in how speech is built, even when it sounds right to people. Zigard learned them from public recordings of real and generated Hindi speech.</p></div>
            <div className="fact" data-reveal data-delay=".08"><h3 className="fact-h">Phone-line sound</h3><p>It was tested through the codecs phone calls use, so a compressed call doesn't confuse it.</p></div>
            <div className="fact" data-reveal data-delay=".16"><h3 className="fact-h">Honest limits</h3><p>It has only learned Hindi. English and browser recordings give more "can't tell" answers, and a brand-new cloning tool can still slip past.</p></div>
          </div>
          <div className="actions"><a className="btn btn-lg btn-accent" href="/check/" data-magnetic>Check a recording</a><a className="btn btn-lg btn-ghost" href="/results/">See the results</a></div>
        </div>
      </section>
    </>
  );
}
