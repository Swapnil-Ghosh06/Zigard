import { useState, type DragEvent } from "react";
import { API_BASE } from "../api";
import {
  DROPZONE_HINDI,
  EXAMPLE_REAL_PEAKS,
  EXAMPLE_REAL_RESULT,
  HERO_HINDI,
  LICENCES_URL,
  PITCH_URL,
  REPO_GITHUB_URL,
  RESULTS_F21_URL,
  RESULTS_F22_URL,
} from "../sampleData";
import { CallStrip } from "./CallStrip";

interface LandingViewProps {
  onPickFile: () => void;
  onDropFile: (file: File) => void;
  onRunRealSample: () => void;
  onRunClonedSample: () => void;
  onOpenExampleResult: () => void;
}

export function LandingView({
  onPickFile,
  onDropFile,
  onRunRealSample,
  onRunClonedSample,
  onOpenExampleResult,
}: LandingViewProps) {
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      onDropFile(file);
    }
  };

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

        <div
          className={isDragging ? "dropzone dropzone-dragover" : "dropzone"}
          role="button"
          tabIndex={0}
          aria-label="Drop a recording here, or choose a file"
          onClick={onPickFile}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onPickFile();
            }
          }}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          {isDragging ? (
            <p className="dropzone-primary">Drop to check it</p>
          ) : (
            <>
              <div className="dropzone-main">
                <p className="dropzone-primary">Drop a recording here, or choose a file</p>
                <p className="dropzone-hindi" lang="hi">
                  {DROPZONE_HINDI}
                </p>
                <p className="caption">MP3, M4A, WAV or OGG, up to 10 minutes</p>
              </div>
              <button
                type="button"
                className="btn-primary"
                onClick={(e) => {
                  e.stopPropagation();
                  onPickFile();
                }}
              >
                Choose a file
              </button>
            </>
          )}
        </div>

        <p className="caption privacy-line">
          Your recording is checked and then deleted. Nothing is stored.
        </p>

        <div className="sample-links">
          <span className="caption">No recording?</span>
          <button type="button" className="text-action" onClick={onRunRealSample}>
            Try a real Hindi call
          </button>
          <button type="button" className="text-action" onClick={onRunClonedSample}>
            Try a cloned Hindi call
          </button>
        </div>

        <div className="example-wrap">
          <button
            type="button"
            className="example-strip-btn"
            onClick={onOpenExampleResult}
            aria-label="Open example result for a real Hindi call"
          >
            <CallStrip
              seconds={EXAMPLE_REAL_RESULT.seconds}
              timeline={EXAMPLE_REAL_RESULT.timeline}
              suspicious={EXAMPLE_REAL_RESULT.suspicious}
              peaks={EXAMPLE_REAL_PEAKS}
              interactive={false}
              animate={false}
            />
            <span className="example-caption">
              <span className="verdict-square mark-real" aria-hidden="true" />
              <span>Example result: Sounds like a real person (Hindi call). Open this sample</span>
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
