import type { AppErrorState } from "../types";

interface ErrorViewProps {
  error: AppErrorState;
  onRetry: () => void;
  onChooseFile: () => void;
}

export function ErrorView({ error, onRetry, onChooseFile }: ErrorViewProps) {
  const canRetry = error.code === "network" || error.code === "model_unavailable";

  return (
    <section className="error-section container-read" role="alert">
      <div className="verdict-mark-row">
        <span className="verdict-square mark-cloned" aria-hidden="true" />
      </div>
      <h1 className="error-message">{error.message}</h1>

      <div className="error-actions">
        {canRetry && error.file ? (
          <>
            <button type="button" className="btn-primary" onClick={onRetry}>
              Try again
            </button>
            <button type="button" className="text-action" onClick={onChooseFile}>
              Choose another file
            </button>
          </>
        ) : (
          <button type="button" className="btn-primary" onClick={onChooseFile}>
            Choose another file
          </button>
        )}
      </div>
    </section>
  );
}
