import { useRef } from 'react';

export default function ControlPanel({ onFileSelect, isReady, isPlaying, onPlay, onReset, status, progress }) {
  const fileRef = useRef();

  const handleFile = (e) => {
    const file = e.target.files[0];
    if (file) onFileSelect(file);
  };

  return (
    <div className="control-panel">
      <h1>Vocal Manifold</h1>
      <input
        ref={fileRef}
        type="file"
        accept="audio/*"
        onChange={handleFile}
      />
      <div className="button-row">
        <button
          className={isReady ? 'active' : ''}
          onClick={onPlay}
          disabled={!isReady}
        >
          {isPlaying ? 'PAUSE' : 'PLAY'}
        </button>
        <button
          className={isReady ? 'active' : ''}
          onClick={onReset}
          disabled={!isReady}
        >
          RESET
        </button>
      </div>
      <div className="status">{status}</div>
      {progress !== null && progress >= 0 && progress < 100 && (
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${progress}%` }} />
        </div>
      )}
    </div>
  );
}
