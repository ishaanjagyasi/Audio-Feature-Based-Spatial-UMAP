import { useRef, useEffect, useCallback } from 'react';
import { NOTE_NAMES } from '../utils/constants';
import { lookupChord, parseChordName } from '../utils/helpers';

const TONNETZ_W = 200;
const TONNETZ_H = 160;

export default function TonnetzPanel({ vizData, currentTime }) {
  const canvasRef = useRef(null);
  const cacheRef = useRef(null);
  const nodesRef = useRef([]);
  const pcPosRef = useRef({});

  const renderBase = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !vizData) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = TONNETZ_W * dpr;
    canvas.height = TONNETZ_H * dpr;
    canvas.style.width = TONNETZ_W + 'px';
    canvas.style.height = TONNETZ_H + 'px';
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#1a1a22';
    ctx.fillRect(0, 0, TONNETZ_W, TONNETZ_H);

    const keyRoot = vizData.key ? vizData.key.key_root : 0;
    const cellW = 28, rowH = 20, nRows = 7, bigR = 8;
    const startPC0 = ((keyRoot + 10) % 12 + 12) % 12;
    const centerX = TONNETZ_W / 2, centerY = TONNETZ_H / 2;
    const offsetX = centerX, offsetY = centerY - 3 * rowH;
    const colMin = Math.floor(-centerX / cellW) - 2;
    const colMax = Math.ceil(centerX / cellW) + 2;

    const nodes = [];
    const pcPos = {};
    for (let p = 0; p < 12; p++) pcPos[p] = [];
    const nodeMap = {};

    for (let row = 0; row < nRows; row++) {
      for (let col = colMin; col <= colMax; col++) {
        const isOdd = row % 2 === 1;
        const sx = offsetX + (col + (isOdd ? 0.5 : 0)) * cellW;
        const sy = offsetY + row * rowH;
        if (sx < -cellW || sx > TONNETZ_W + cellW) continue;
        const pc = (((startPC0 - Math.floor(row / 2) * 7 - (row % 2) * 3 + col) % 12) + 12) % 12;
        const node = { col, row, pc, sx, sy };
        nodes.push(node);
        pcPos[pc].push({ sx, sy });
        nodeMap[`${col},${row}`] = node;
      }
    }

    // Lines
    ctx.strokeStyle = 'rgba(255,255,255,0.1)';
    ctx.lineWidth = 0.8;
    for (const n of nodes) {
      const isOdd = n.row % 2 === 1;
      const hr = nodeMap[`${n.col + 1},${n.row}`];
      if (hr) { ctx.beginPath(); ctx.moveTo(n.sx, n.sy); ctx.lineTo(hr.sx, hr.sy); ctx.stroke(); }
      if (n.row < nRows - 1) {
        const dr = nodeMap[`${n.col + (isOdd ? 1 : 0)},${n.row + 1}`];
        if (dr) { ctx.beginPath(); ctx.moveTo(n.sx, n.sy); ctx.lineTo(dr.sx, dr.sy); ctx.stroke(); }
        const dl = nodeMap[`${n.col + (isOdd ? 0 : -1)},${n.row + 1}`];
        if (dl) { ctx.beginPath(); ctx.moveTo(n.sx, n.sy); ctx.lineTo(dl.sx, dl.sy); ctx.stroke(); }
      }
    }

    // Circles
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const n of nodes) {
      ctx.beginPath();
      ctx.arc(n.sx, n.sy, bigR, 0, Math.PI * 2);
      ctx.fillStyle = '#1a1a22';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.18)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.font = '7px Courier New';
      ctx.fillStyle = 'rgba(255,255,255,0.3)';
      ctx.fillText(NOTE_NAMES[n.pc], n.sx, n.sy);
    }

    cacheRef.current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    nodesRef.current = nodes;
    pcPosRef.current = pcPos;
  }, [vizData]);

  useEffect(() => {
    renderBase();
  }, [renderBase]);

  // Update chord overlay
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !cacheRef.current || !vizData) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    ctx.putImageData(cacheRef.current, 0, 0);

    const seg = lookupChord(vizData.chords, currentTime);
    if (!seg) return;
    const parsed = parseChordName(seg.chord);
    if (!parsed) return;

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.scale(dpr, dpr);

    const rootPC = parsed.rootIdx;
    const chordPCs = parsed.pitchClasses;
    const triadPCs = chordPCs.slice(0, 3);
    const extPCs = chordPCs.slice(3);
    const bigR = 8;
    const cx = TONNETZ_W / 2, cy = TONNETZ_H / 2;
    const tonnetzPCPos = pcPosRef.current;

    let bestRoot = null, bestDist = Infinity;
    for (const p of (tonnetzPCPos[rootPC] || [])) {
      const d = Math.hypot(p.sx - cx, p.sy - cy);
      if (d < bestDist) { bestDist = d; bestRoot = p; }
    }
    if (!bestRoot) { ctx.restore(); return; }

    const triad = [{ sx: bestRoot.sx, sy: bestRoot.sy, pc: rootPC, isRoot: true }];
    for (const pc of triadPCs) {
      if (pc === rootPC) continue;
      let nearest = null, nearDist = Infinity;
      for (const p of (tonnetzPCPos[pc] || [])) {
        const d = Math.hypot(p.sx - bestRoot.sx, p.sy - bestRoot.sy);
        if (d < nearDist) { nearDist = d; nearest = p; }
      }
      if (nearest) triad.push({ sx: nearest.sx, sy: nearest.sy, pc, isRoot: false });
    }
    if (triad.length < 2) { ctx.restore(); return; }

    const extensions = [];
    for (const pc of extPCs) {
      let nearest = null, nearDist = Infinity, anchor = null;
      for (const p of (tonnetzPCPos[pc] || [])) {
        for (const tn of triad) {
          const d = Math.hypot(p.sx - tn.sx, p.sy - tn.sy);
          if (d < nearDist) { nearDist = d; nearest = p; anchor = tn; }
        }
      }
      if (nearest) extensions.push({ sx: nearest.sx, sy: nearest.sy, pc, isRoot: false, ax: anchor.sx, ay: anchor.sy });
    }

    if (triad.length >= 3) {
      const tCX = triad.reduce((s, p) => s + p.sx, 0) / 3;
      const tCY = triad.reduce((s, p) => s + p.sy, 0) / 3;
      const sorted = [...triad].sort((a, b) => Math.atan2(a.sy - tCY, a.sx - tCX) - Math.atan2(b.sy - tCY, b.sx - tCX));
      ctx.beginPath();
      ctx.moveTo(sorted[0].sx, sorted[0].sy);
      ctx.lineTo(sorted[1].sx, sorted[1].sy);
      ctx.lineTo(sorted[2].sx, sorted[2].sy);
      ctx.closePath();
      ctx.fillStyle = 'rgba(255,255,255,0.12)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    } else {
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(triad[0].sx, triad[0].sy);
      ctx.lineTo(triad[1].sx, triad[1].sy);
      ctx.stroke();
    }

    for (const ext of extensions) {
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ext.ax, ext.ay);
      ctx.lineTo(ext.sx, ext.sy);
      ctx.stroke();
    }

    for (const p of [...triad, ...extensions]) {
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, bigR, 0, Math.PI * 2);
      ctx.fillStyle = '#fff';
      ctx.fill();
      ctx.font = 'bold 8px Courier New';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#1a1a22';
      ctx.fillText(NOTE_NAMES[p.pc], p.sx, p.sy);
      if (p.isRoot) {
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, bigR + 3, 0, Math.PI * 2);
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
    ctx.restore();
  }, [vizData, currentTime]);

  if (!vizData) return null;

  return (
    <div className="tonnetz-panel">
      <canvas ref={canvasRef} />
    </div>
  );
}
