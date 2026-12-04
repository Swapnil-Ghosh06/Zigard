import { useEffect, useRef, useState } from "react";
import { LEVEL_WORDS, VERDICT_HINDI } from "../sampleData";
import type { AnalyzeResponse, ModelOption, PeakPair, Verdict } from "../types";
import { CallStrip } from "./CallStrip";

interface ResultViewProps {
  result: AnalyzeResponse;
  file: File | null;
  peaks: PeakPair[] | null;
  sampleCredit?: string | null;
  models: ModelOption[];
  selectedModelId: string;
  reanalyzing: boolean;
  onChangeModel: (modelId: string) => void;
}

function verdictMarkClass(verdict: Verdict): string {
  if (verdict === "likely_real") return "verdict-square mark-real";
  if (verdict === "unsure") return "verdict-square mark-unsure";
  return "verdict-square mark-cloned";
}

export function ResultView({
  result,
  file,
  peaks,
  sampleCredit = null,
  models,
  selectedModelId,
  reanalyzing,
  onChangeModel,
}: ResultViewProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const segmentEndRef = useRef<number | null>(null);

  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [activePartIndex, setActivePartIndex] = useState<number | null>(null);
  const [playbackError, setPlaybackError] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setAudioUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setAudioUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setActivePartIndex(null);
    setPlaybackError(null);
    segmentEndRef.current = null;
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [result, file]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;

    const tick = () => {
      const t = audio.currentTime || 0;
      setCurrentTime(t);
      if (segmentEndRef.current !== null && t >= segmentEndRef.current) {
        audio.pause();
        segmentEndRef.current = null;
        setActivePartIndex(null);
        setIsPlaying(false);
        return;
      }
      if (!audio.paused && !audio.ended) {
        rafRef.current = requestAnimationFrame(tick);
      }
    };

    if (isPlaying) {
      rafRef.current = requestAnimationFrame(tick);
    }
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [isPlaying]);

  const stopPlayback = () => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.pause();
    segmentEndRef.current = null;
    setActivePartIndex(null);
    setIsPlaying(false);
  };

  const playFrom = (startS: number, endS: number | null, partIndex: number | null) => {
    const audio = audioRef.current;
    if (!audio || !audioUrl) return;

    const startPlayback = () => {
      const dur =
        Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : result.seconds;
      const clampedStart = Math.min(Math.max(0, startS), Math.max(0, dur - 0.05));
      segmentEndRef.current = endS !== null ? Math.min(dur, endS) : null;
      setActivePartIndex(partIndex);
      setPlaybackError(null);
      audio.currentTime = clampedStart;
      setCurrentTime(clampedStart);
      void audio.play().then(
        () => setIsPlaying(true),
        () => {
          setIsPlaying(false);
          setActivePartIndex(null);
          setPlaybackError("Your browser couldn't play this audio format.");
        },
      );
    };

    if (audio.readyState >= 1) {
      startPlayback();
    } else {
      audio.addEventListener("loadedmetadata", startPlayback, { once: true });
      audio.load();
    }
  };

  const togglePlayAll = () => {
    const audio = audioRef.current;
    if (!audio || !audioUrl) return;
    if (isPlaying) {
      stopPlayback();
      return;
    }
    const dur =
      Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : result.seconds;
    const resumeAt = currentTime >= dur - 0.08 ? 0 : currentTime;
    playFrom(resumeAt, null, null);
  };

  const handleSeek = (targetSeconds: number) => {
    const audio = audioRef.current;
    segmentEndRef.current = null;
    setActivePartIndex(null);
    setCurrentTime(targetSeconds);
    if (audio && audioUrl && audio.readyState >= 1) {
      const dur =
        Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : result.seconds;
      audio.currentTime = Math.min(Math.max(0, targetSeconds), dur);
    }
  };

  const handlePlayPart = (idx: number, startS: number, endS: number) => {
    if (isPlaying && activePartIndex === idx) {
      stopPlayback();
      return;
    }
    playFrom(startS, endS, idx);
  };

  const showScamHelp = result.verdict === "unsure" || result.verdict === "likely_cloned";
  const modelChoices =
    models.length > 0 ? models : [{ id: result.model.id, label: result.model.label, default: true }];

  return (
    <article className="result-page">
      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          preload="metadata"
          onEnded={() => {
            segmentEndRef.current = null;
            setActivePartIndex(null);
            setIsPlaying(false);
          }}
        />
      )}

      <section className="container-hero result-verdict-wrap">
        <h1 className="verdict-headline">
          <span
            className={`${verdictMarkClass(result.verdict)} verdict-inline-mark`}
            aria-hidden="true"
          />
          <span>{result.headline}</span>
        </h1>
        <p className="verdict-headline-hi" lang="hi">
          {VERDICT_HINDI[result.verdict]}
        </p>
        <p className="body-text result-reason">{result.reason}</p>
      </section>

      <section className="container-hero result-strip-wrap">
        <CallStrip
          seconds={result.seconds}
          timeline={result.timeline}
          suspicious={result.suspicious}
          peaks={peaks}
          currentTime={currentTime}
          showPlayhead={isPlaying || currentTime > 0}
          interactive={true}
          animate={true}
          onSeek={handleSeek}
        />

        <div className="strip-controls-row">
          <div className="play-btn-wrap">
            <button
              type="button"
              className="btn-primary play-btn"
              onClick={togglePlayAll}
              disabled={!audioUrl}
              aria-label={isPlaying ? "Pause recording" : "Play recording"}
            >
              {isPlaying ? (
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                  <rect x="1.5" y="1" width="2.5" height="8" fill="currentColor" />
                  <rect x="6" y="1" width="2.5" height="8" fill="currentColor" />
                </svg>
              ) : (
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                  <polygon points="2,1 9,5 2,9" fill="currentColor" />
                </svg>
              )}
              <span>{isPlaying ? "Pause" : "Play"}</span>
            </button>
            {playbackError && <span className="caption">{playbackError}</span>}
          </div>

          <div className="strip-legend" aria-label="Timeline legend">
            <span className="legend-item">
              <span className="legend-swatch swatch-real" aria-hidden="true" />
              <span>sounds real</span>
            </span>
            <span className="legend-item">
              <span className="legend-swatch swatch-unsure" aria-hidden="true" />
              <span>slightly unusual</span>
            </span>
            <span className="legend-item">
              <span className="legend-swatch swatch-cloned" aria-hidden="true" />
              <span>sounds machine-made</span>
            </span>
          </div>
        </div>
      </section>

      <section className="container-read result-section">
        <h2 className="section-heading">Where it sounded wrong</h2>
        {result.suspicious.length === 0 ? (
          <p className="body-text">Nothing in this recording sounded machine-made.</p>
        ) : (
          <ul className="suspicious-list">
            {result.suspicious.map((item, idx) => {
              const partPlaying = isPlaying && activePartIndex === idx;
              return (
                <li key={`${item.label}-${idx}`} className="suspicious-row">
                  <span className="suspicious-time">{item.label}</span>
                  <span className={`suspicious-level level-${item.level}`}>
                    {LEVEL_WORDS[item.level]}
                  </span>
                  <button
                    type="button"
                    className="text-action suspicious-play-btn"
                    disabled={!audioUrl}
                    onClick={() => handlePlayPart(idx, item.start_s, item.end_s)}
                  >
                    <svg width="8" height="8" viewBox="0 0 10 10" aria-hidden="true">
                      {partPlaying ? (
                        <>
                          <rect x="1.5" y="1" width="2.5" height="8" fill="currentColor" />
                          <rect x="6" y="1" width="2.5" height="8" fill="currentColor" />
                        </>
                      ) : (
                        <polygon points="2,1 9,5 2,9" fill="currentColor" />
                      )}
                    </svg>
                    <span>{partPlaying ? "Stop this part" : "Play this part"}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="container-read result-section">
        <h2 className="section-heading">How far to trust this</h2>
        <ul className="notes-list">
          {result.notes.map((note, idx) => (
            <li key={idx}>{note}</li>
          ))}
        </ul>

        {showScamHelp && (
          <p className="body-text scam-help-line">
            If you think this was a scam call: call{" "}
            <a href="tel:1930" className="inline-link">
              1930
            </a>{" "}
            (national cyber-crime helpline) or report at{" "}
            <a
              href="https://cybercrime.gov.in"
              target="_blank"
              rel="noreferrer"
              className="inline-link"
            >
              cybercrime.gov.in
            </a>
            . Don&apos;t share OTPs.
          </p>
        )}

        {sampleCredit && <p className="caption sample-credit">{sampleCredit}</p>}
      </section>

      <div className="container-hero">
        <hr className="section-rule" />
      </div>

      <section className="container-hero model-footer">
        <label htmlFor="zigard-model-select" className="caption">
          Model:
        </label>
        <select
          id="zigard-model-select"
          className="model-select"
          value={selectedModelId}
          disabled={!file || reanalyzing}
          onChange={(e) => onChangeModel(e.target.value)}
        >
          {modelChoices.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        {reanalyzing && <span className="caption">Checking again...</span>}
      </section>
    </article>
  );
}
