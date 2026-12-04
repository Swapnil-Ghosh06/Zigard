interface AnalyzingViewProps {
  fileName: string;
  uploadFraction: number;
}

export function AnalyzingView({ fileName, uploadFraction }: AnalyzingViewProps) {
  const uploadingDone = uploadFraction >= 0.999;

  return (
    <section className="status-section container-read" aria-live="polite">
      <p className="status-filename">{fileName}</p>
      <h1 className="status-heading">Listening to the recording...</h1>

      <div className="progress-stack" role="status" aria-label="Analyzing audio">
        <div className="progress-track">
          <div
            className="progress-bar-determinate"
            style={{ width: `${Math.round(uploadFraction * 100)}%` }}
          />
        </div>

        {uploadingDone && (
          <div className="progress-track">
            <div className="progress-bar-indeterminate" />
          </div>
        )}
      </div>

      <p className="caption">Typical time: a few seconds per minute of audio</p>
    </section>
  );
}
