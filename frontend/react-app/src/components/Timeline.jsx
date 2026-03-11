import { useRef, useEffect, useCallback } from 'react';
import { formatTime, tensionColor, lookupChord } from '../utils/helpers';

export default function Timeline({ vizData, currentTime, onSeek }) {
  const tensionRef = useRef(null);
  const tensionCacheRef = useRef(null);

  const renderTensionContour = useCallback(() => {
    const canvas = tensionRef.current;
    if (!canvas || !vizData?.chords?.length) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = rect.width;
    const h = 34;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#111';
    ctx.fillRect(0, 0, w, h);
    const dur = vizData.duration;
    for (const seg of vizData.chords) {
      const x1 = (seg.start / dur) * w;
      const x2 = (seg.end / dur) * w;
      const t = seg.tension || 0;
      ctx.fillStyle = tensionColor(t);
      ctx.fillRect(x1, 0, x2 - x1, h);
    }
    tensionCacheRef.current = ctx.getImageData(0, 0, canvas.width, canvas.height);
  }, [vizData]);

  useEffect(() => {
    renderTensionContour();
    const handleResize = () => renderTensionContour();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [renderTensionContour]);

  if (!vizData) return null;

  const seg = lookupChord(vizData.chords, currentTime);
  const scrubberValue = Math.round((currentTime / vizData.duration) * 1000);

  const handleTensionClick = (e) => {
    const rect = e.target.getBoundingClientRect();
    const t = ((e.clientX - rect.left) / rect.width) * vizData.duration;
    onSeek(t);
  };

  const handleScrub = (e) => {
    const t = (e.target.value / 1000) * vizData.duration;
    onSeek(t);
  };

  return (
    <div className="timeline">
      <div className="chord-info-row">
        <div className="chord-display">{seg ? seg.chord : '\u2014'}</div>
        <span className="key-display">{vizData.key?.key_name || ''}</span>
      </div>
      <canvas
        ref={tensionRef}
        className="tension-contour"
        onClick={handleTensionClick}
      />
      <div className="timeline-row">
        <span>{formatTime(currentTime)}</span>
        <input
          type="range"
          className="scrubber"
          min="0"
          max="1000"
          value={scrubberValue}
          step="1"
          onChange={handleScrub}
        />
        <span>{formatTime(vizData.duration)}</span>
      </div>
    </div>
  );
}
