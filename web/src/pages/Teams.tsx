import { useEffect, useRef } from "react";
import { API_DOCS, PILOT_CONTACT, PILOT_SUMMARY } from "../components/Layout";
import { Orb } from "../components/Orb";
import { ResultCard, animateCard, toBars } from "../components/ResultCard";
import { createScan } from "../lib/canvases";
import { DEMO_REAL } from "../lib/demo";
import { ScrollTrigger, headline, onReady } from "../lib/motion";

export function Teams() {
  const h1 = useRef<HTMLHeadingElement>(null);
  const scanCv = useRef<HTMLCanvasElement>(null);
  const card = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const s = createScan(scanCv.current!, DEMO_REAL.peaks);
    const off = onReady(() => {
      headline(h1.current, 0.1);
      ScrollTrigger.create({ trigger: card.current, start: "top 75%", once: true, onEnter: () => animateCard(card.current) });
    });
    return () => { off(); s.destroy(); };
  }, []);

  return (
    <>
      <section className="page-hero">
        <div className="wrap split">
          <div>
            <span className="kicker" data-reveal="pop"><i />For banks and call centres</span>
            <h1 className="display" ref={h1} style={{ marginTop: 24 }}>
              <span className="ln"><span>Screen calls for</span></span><span className="ln"><span>cloned voices.</span></span>
            </h1>
            <p className="lede" data-reveal data-delay=".4" style={{ marginTop: 24 }}>Send call recordings to the Zigard service from your own systems. You get the same plain answer people see, with the time ranges that sounded wrong.</p>
            <div className="actions">
              <a className="btn btn-lg btn-accent" href="#pilot" data-magnetic data-reveal="pop" data-delay=".55">Talk to us about a pilot</a>
              <a className="btn btn-lg btn-ghost" href="#api" data-reveal="pop" data-delay=".62">Read the API</a>
            </div>
          </div>
          <Orb chips={false} decorative style={{ maxWidth: 480 }} />
        </div>
      </section>

      <section className="section-tight">
        <div className="wrap">
          <div className="feature" id="api">
            <div>
              <h2 className="h2" data-reveal>One request per recording</h2>
              <p className="lede" data-reveal style={{ marginTop: 14 }}>Post the audio file; get a verdict, a reason in plain words, notes on reliability, and a timeline of 4-second pieces. No raw scores to calibrate.</p>
              <div className="actions"><a className="btn btn-ghost" href={API_DOCS}>API documentation</a></div>
            </div>
            <div className="feature-art feature-code" data-reveal="zoom">
              <pre className="code" aria-label="Example request and response"><span className="k">POST</span>{` /analyze   file=@call.m4a  model=v2

200 OK
{
  "verdict": "likely_cloned",
  "headline": "Sounds like a cloned voice",
  "reason": "The whole recording sounded machine-made.",
  "timeline": [
    { "start_s": 0.28, "end_s": 4.28, "level": "cloned" },
    { "start_s": 4.28, "end_s": 8.28, "level": "cloned" }
  ]
}`}</pre>
            </div>
          </div>
          <div className="feature">
            <div>
              <h2 className="h2" data-reveal>Recordings are not kept</h2>
              <p className="lede" data-reveal style={{ marginTop: 14 }}>Each file is checked in a temporary folder and deleted when the answer is sent. The service can run inside your own network, with the address set by your team.</p>
            </div>
            <div className="feature-art" data-reveal="zoom"><canvas ref={scanCv} aria-hidden="true" /></div>
          </div>
          <div className="feature" id="pilot">
            <div>
              <h2 className="h2" data-reveal>Start with a pilot</h2>
              <p className="lede" data-reveal style={{ marginTop: 14 }}>We run Zigard on a sample of your past calls, report how often it flags real customers and how many known fraud calls it catches, and agree thresholds with your risk team before anything goes live.</p>
              <div className="actions"><a className="btn btn-accent" href={PILOT_SUMMARY} data-magnetic>Read the pilot summary</a><a className="btn btn-ghost" href={PILOT_CONTACT}>Ask about a pilot on GitHub</a></div>
            </div>
            <div className="feature-art" data-reveal="zoom">
              <div style={{ width: "100%" }}><ResultCard ref={card} result={DEMO_REAL.result} bars={toBars(DEMO_REAL.peaks)} compact /></div>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
