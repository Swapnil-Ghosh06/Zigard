import { useState, type DragEvent } from "react";
import { DROPZONE_HINDI } from "../sampleData";

interface DropZoneProps {
  compact?: boolean;
  onPickFile: () => void;
  onDropFile: (file: File) => void;
}

export function DropZone({ compact = false, onPickFile, onDropFile }: DropZoneProps) {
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

  const classes = [
    "dropzone",
    compact ? "dropzone-compact" : "",
    isDragging ? "dropzone-dragover" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div
      className={classes}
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
            <p className="dropzone-primary dropzone-desktop-only">
              Drop a recording here, or choose a file
            </p>
            <p className="dropzone-hindi" lang="hi">
              {DROPZONE_HINDI}
            </p>
            <p className="caption">MP3, M4A, WAV or OGG, up to 10 minutes</p>
          </div>
          <button
            type="button"
            className="btn-primary dropzone-btn-desktop"
            onClick={(e) => {
              e.stopPropagation();
              onPickFile();
            }}
          >
            Choose a file
          </button>
          <button
            type="button"
            className="btn-primary dropzone-btn-mobile"
            onClick={(e) => {
              e.stopPropagation();
              onPickFile();
            }}
          >
            Choose a recording
          </button>
        </>
      )}
    </div>
  );
}
