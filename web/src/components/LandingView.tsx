import { API_BASE } from "../api";
import {
  HERO_HINDI,
  LICENCES_URL,
  PITCH_URL,
  REPO_GITHUB_URL,
  RESULTS_F21_URL,
  RESULTS_F22_URL,
} from "../sampleData";
import type { AnalyzeResponse, PeakPair, SampleEntry } from "../types";
import { CallStrip } from "./CallStrip";
import { DropZone } from "./DropZone";

interface LandingViewProps {
  availableSamples: SampleEntry[];
  exampleResult: AnalyzeResponse;
  examplePeaks: PeakPair[] | null;
  onPickFile: () => void;
  onDropFile: (file: File) => void;
  onRunSample: (sample: SampleEntry) => void;
  onOpenExampleResult: () => void;
}

function sampleButtonText(sample: SampleEntry): string {
  if (sample.id === "real") return "Try a real Hindi call";
  if (sample.id === "cloned") return "Try an AI Hindi voice";
  return sample.label;
}

export function LandingView({
  availableSamples,
  exampleResult,
  examplePeaks,
  onPickFile,
  onDropFile,
  onRunSample,
  onOpenExampleResult,
}: LandingViewProps) {
  return (
    <div className="landing">
      <section className="hero container-hero">
        <div className="hero-copy">
          <h1 className="hero-title">Was that voice on the call real?</h1>
          <p className="hero-title-hi" lang="hi">
            {HERO_HINDI}
          </p>
          <p className="body-text hero-sub">
            Upload a call recording. Zigard listens for the marks AI voice cloning leaves
            and tells you, in plain words, what it heard.
          </p>
        </div>

        <DropZone onPickFile={onPickFile} onDropFile={onDropFile} />

        <p className="caption privacy-line">
          Your recording is checked and then deleted. Nothing is stored.
        </p>

        {availableSamples.length > 0 && (
          <div className="sample-links-wrap">
            <span className="caption sample-prefix">No recording?</span>
            <div className="sample-links-row">
              {availableSamples.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className="text-action"
                  title={sample.label}
                  onClick={() => onRunSample(sample)}
                >
                  {sampleButtonText(sample)}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="example-wrap">
          <button
            type="button"
            className="example-strip-btn"
            onClick={onOpenExampleResult}
            aria-label="Open example result for an AI voice from Indic Parler-TTS"
          >
            <CallStrip
              seconds={exampleResult.seconds}
              timeline={exampleResult.timeline}
              suspicious={exampleResult.suspicious}
              peaks={examplePeaks}
              interactive={false}
              animate={false}
            />
            <span className="example-caption">
              <span className="verdict-square mark-cloned" aria-hidden="true" />
              <span>Example: an AI voice (Indic Parler-TTS). Open this result</span>
            </span>
          </button>
        </div>
      </section>

      <div className="container-hero">
        <hr className="section-rule" />
      </div>

      <section id="how-it-works" className="container-read content-section">
        <h2 className="section-heading">How it works</h2>
        <ol className="numbered-list">
          <li>You upload a recording. It is checked and then deleted; nothing is kept.</li>
          <li>
            Zigard listens to it in 4-second pieces, the way a fraud analyst would replay a call.
          </li>
          <li>You get one answer: sounds real, can&apos;t tell, or sounds cloned, and where.</li>
        </ol>
      </section>

      <div className="container-hero">
        <hr className="section-rule" />
      </div>

      <section className="container-read content-section">
        <h2 className="section-heading">What it can and can&apos;t do</h2>
        <ul className="claims-list">
          <li>
            <span>
              On Hindi phone calls, it caught 70 out of 70 cloned calls in our tests and wrongly
              flagged 0 out of 20 real ones.
            </span>{" "}
            <a href={RESULTS_F21_URL} target="_blank" rel="noreferrer" className="inline-link">
              Read F21 results
            </a>
          </li>
          <li>
            <span>
              It has only learned Hindi so far. Real English recordings get &quot;can&apos;t tell&quot; about
              1 time in 5.
            </span>{" "}
            <a href={RESULTS_F22_URL} target="_blank" rel="noreferrer" className="inline-link">
              Read F22 measurements
            </a>
          </li>
          <li>
            <span>
              Background noise suppression in browser recordings roughly doubles false alarms
              compared to a clean upload.
            </span>{" "}
            <a href={RESULTS_F22_URL} target="_blank" rel="noreferrer" className="inline-link">
              See condition checks
            </a>
          </li>
          <li>
            <span>
              A brand-new cloning tool it has never heard can still slip past it.
            </span>{" "}
            <a href={RESULTS_F21_URL} target="_blank" rel="noreferrer" className="inline-link">
              See held-out checks
            </a>
          </li>
        </ul>
      </section>

      <div className="container-hero">
        <hr className="section-rule" />
      </div>

      <section id="for-teams" className="container-read content-section">
        <h2 className="section-heading">For teams</h2>
        <p className="body-text">
          Fraud and risk teams evaluating call screening can call the Zigard service over HTTP
          directly or review the research pilot summary.
        </p>
        <div className="team-links">
          <a href={`${API_BASE}/docs`} target="_blank" rel="noreferrer" className="inline-link">
            API documentation
          </a>
          <a href={PITCH_URL} target="_blank" rel="noreferrer" className="inline-link">
            Pilot summary and contact
          </a>
        </div>
      </section>

      <div className="container-hero">
        <hr className="section-rule" />
      </div>

      <footer className="container-hero site-footer">
        <span className="caption">Research prototype for Hindi phone-call audio</span>
        <div className="footer-links">
          <a href={LICENCES_URL} target="_blank" rel="noreferrer" className="inline-link">
            Data licences
          </a>
          <a href={REPO_GITHUB_URL} target="_blank" rel="noreferrer" className="inline-link">
            GitHub
          </a>
        </div>
      </footer>
    </div>
  );
}
