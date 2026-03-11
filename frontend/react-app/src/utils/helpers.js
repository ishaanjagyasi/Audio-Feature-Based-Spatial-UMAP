import {
  NOTE_NAMES, CHORD_INTERVALS, CHORD_DISSONANCE,
  CIRCLE_OF_FIFTHS_ORDER,
} from './constants';

export function round4(v) {
  return Math.round(v * 10000) / 10000;
}

export function formatTime(s) {
  const m = Math.floor(s / 60);
  return m + ':' + String(Math.floor(s % 60)).padStart(2, '0');
}

export function tensionColor(t) {
  let r, g, b;
  if (t <= 0.5) {
    const s = t / 0.5;
    r = Math.round(s * 255);
    g = Math.round(206 + (215 - 206) * s);
    b = Math.round(209 - 209 * s);
  } else {
    const s = (t - 0.5) / 0.5;
    r = 255;
    g = Math.round(215 - (215 - 68) * s);
    b = Math.round(68 * s);
  }
  return `rgb(${r},${g},${b})`;
}

export function getChordDissonance(name) {
  if (name === 'N') return 0.5;
  for (const suffix of Object.keys(CHORD_DISSONANCE).sort((a, b) => b.length - a.length)) {
    if (name.endsWith(suffix)) return CHORD_DISSONANCE[suffix];
  }
  return 0.5;
}

export function parseChordRoot(name) {
  if (!name || name === 'N') return null;
  let root;
  if (name.length > 1 && name[1] === '#') root = name.substring(0, 2);
  else root = name.substring(0, 1);
  const idx = NOTE_NAMES.indexOf(root);
  return idx >= 0 ? idx : null;
}

export function parseChordName(name) {
  if (!name || name === 'N') return null;
  let root, type;
  if (name.length > 1 && name[1] === '#') {
    root = name.substring(0, 2);
    type = name.substring(2);
  } else {
    root = name.substring(0, 1);
    type = name.substring(1);
  }
  if (!type) type = 'maj';
  const rootIdx = NOTE_NAMES.indexOf(root);
  if (rootIdx < 0) return null;
  const intervals = CHORD_INTERVALS[type] || CHORD_INTERVALS['maj'];
  const pitchClasses = intervals.map(iv => (rootIdx + iv) % 12);
  return { root, rootIdx, type, intervals, pitchClasses };
}

export function computeTension(chord, dissonance, keyRoot) {
  if (chord === 'N') return 0.3;
  const rootIdx = parseChordRoot(chord);
  if (rootIdx === null) return 0.5;
  const cofChord = CIRCLE_OF_FIFTHS_ORDER.indexOf(NOTE_NAMES[rootIdx]);
  const cofKey = CIRCLE_OF_FIFTHS_ORDER.indexOf(NOTE_NAMES[keyRoot]);
  let steps = Math.abs(cofChord - cofKey);
  steps = Math.min(steps, 12 - steps);
  const tonalDist = steps / 6.0;
  return 0.5 * dissonance + 0.5 * tonalDist;
}

export function lookupChord(chords, time) {
  if (!chords) return null;
  for (const seg of chords) {
    if (time >= seg.start && time < seg.end) return seg;
  }
  return chords[chords.length - 1] || null;
}

export function mergeShort(segments, minDur) {
  const m = [...segments];
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < m.length; i++) {
      if (m[i].end - m[i].start < minDur) {
        changed = true;
        const ld = i > 0 ? m[i - 1].end - m[i - 1].start : -1;
        const rd = i < m.length - 1 ? m[i + 1].end - m[i + 1].start : -1;
        if (ld >= rd && ld >= 0) { m[i - 1].end = m[i].end; m.splice(i, 1); }
        else if (rd >= 0) { m[i + 1].start = m[i].start; m.splice(i, 1); }
        break;
      }
    }
  }
  return m;
}

export function rejectStrays(segments) {
  const r = [...segments];
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 1; i < r.length - 1; i++) {
      const dur = r[i].end - r[i].start;
      if (r[i - 1].chord === r[i + 1].chord && r[i].chord !== r[i - 1].chord && dur < 1.0) {
        r[i - 1].end = r[i + 1].end;
        r.splice(i, 2);
        changed = true;
        break;
      }
      if (r[i].chord !== r[i - 1].chord && r[i].chord !== r[i + 1].chord && dur < 0.8) {
        const pd = r[i - 1].end - r[i - 1].start;
        const nd = r[i + 1].end - r[i + 1].start;
        if (pd >= nd) r[i - 1].end = r[i].end;
        else r[i + 1].start = r[i].start;
        r.splice(i, 1);
        changed = true;
        break;
      }
    }
  }
  return r;
}
