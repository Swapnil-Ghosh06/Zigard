import type { AppErrorState } from "../types";
import { DropZone } from "./DropZone";

interface ErrorViewProps {
  error: AppErrorState;
  onRetry: () => void;
  onPickFile: () => void;
  onDropFile: (file: File) => void;
}

export function ErrorView({ error, onRetry, onPickFile, onDropFile }: ErrorViewProps) {
  const canRetry = error.code === "network" || error.code === "model_unavailable";

  return (
    <section className="error-section container-hero" role="alert">
      {error.file && <p className="status-filename">{error.file.name}</p>}

      <h1 className="error-message">
        <span className="verdict-square mark-cloned error-inline-mark" aria-hidden="true" />
        <span>{error.message}</span>
      </h1>

      {canRetry && error.file && (
        <div className="error-retry-row">
          <button type="button" className="btn-primary" onClick={onRetry}>
            Try again
          </button>
        </div>
      )}

      <div className="error-dropzone-wrap">
        <DropZone compact={true} onPickFile={onPickFile} onDropFile={onDropFile} />
      </div>
    </section>
  );
}
