import { useRef, useEffect } from 'react';
import { CIRCLE_OF_FIFTHS_ORDER, NOTE_NAMES } from '../utils/constants';
import { lookupChord, parseChordName } from '../utils/helpers';

export default function CircleOfFifths({ vizData, currentTime }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !vizData) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const w = 120, h = 120;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const cx = w / 2, cy = h / 2, r = 45;
    ctx.strokeStyle = '#333';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    for (let i = 0; i < 12; i++) {
      const angle = -Math.PI / 2 + (i * Math.PI * 2 / 12);
      const nx = cx + r * Math.cos(angle);
      const ny = cy + r * Math.sin(angle);
      ctx.font = '8px Courier New';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#666';
      ctx.fillText(CIRCLE_OF_FIFTHS_ORDER[i], nx, ny);
    }

    const seg = lookupChord(vizData.chords, currentTime);
    if (seg) {
      const parsed = parseChordName(seg.chord);
      if (parsed) {
        const cofIdx = CIRCLE_OF_FIFTHS_ORDER.indexOf(NOTE_NAMES[parsed.rootIdx]);
        if (cofIdx >= 0) {
          const angle = -Math.PI / 2 + (cofIdx * Math.PI * 2 / 12);
          const nx = cx + r * Math.cos(angle);
          const ny = cy + r * Math.sin(angle);
          ctx.beginPath();
          ctx.arc(nx, ny, 10, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(0,255,255,0.3)';
          ctx.fill();
          ctx.strokeStyle = '#0ff';
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.font = 'bold 9px Courier New';
          ctx.fillStyle = '#fff';
          ctx.fillText(CIRCLE_OF_FIFTHS_ORDER[cofIdx], nx, ny);
        }
      }
    }
  }, [vizData, currentTime]);

  if (!vizData) return null;

  const seg = lookupChord(vizData.chords, currentTime);

  return (
    <div className="cof-panel">
      <canvas ref={canvasRef} />
      <div className="cof-chord-label">{seg ? seg.chord : ''}</div>
    </div>
  );
}
