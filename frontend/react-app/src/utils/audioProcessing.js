import { STEMS, FRAME_SIZE, HOP_SIZE, SR, SILENCE_THRESHOLD } from './constants';
import {
  round4, getChordDissonance, computeTension,
  mergeShort, rejectStrays,
} from './helpers';

const NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const FLAT_TO_SHARP = { 'Bb': 'A#', 'Eb': 'D#', 'Ab': 'G#', 'Db': 'C#', 'Gb': 'F#' };

function essentiaNoteName(name) {
  return FLAT_TO_SHARP[name] || name;
}

// ========== DEMUCS SOURCE SEPARATION ==========

export async function separateStems(file, audioCtx, onProgress) {
  onProgress?.('Loading Demucs model (~54 MB)...', 0);

  const modelResp = await fetch('/models/htdemucs.ort.gzipped');
  if (!modelResp.ok) throw new Error('Failed to fetch model weights');
  const modelBuffer = await modelResp.arrayBuffer();
  onProgress?.('Model loaded. Initializing WASM...', 20);

  const arrayBuf = await file.arrayBuffer();
  const audioBuf = await audioCtx.decodeAudioData(arrayBuf);
  const leftChannel = audioBuf.getChannelData(0);
  const rightChannel = audioBuf.numberOfChannels > 1 ? audioBuf.getChannelData(1) : leftChannel;
  onProgress?.('Audio decoded. Starting separation...', 25);

  return new Promise((resolve, reject) => {
    const worker = new Worker('/js/demucs-worker.js');

    worker.onmessage = (e) => {
      if (e.data.msg === 'PROGRESS_UPDATE') {
        const pct = 25 + Math.round(e.data.data * 70);
        onProgress?.(`Separating stems... ${Math.round(e.data.data * 100)}%`, pct);
      } else if (e.data.msg === 'PROCESSING_DONE') {
        onProgress?.('Separation complete!', 95);
        const waveforms = e.data.waveforms;
        const stems = {};
        const stemAudioBuffers = {};
        const stemNames = ['drums', 'bass', 'other', 'vocals'];

        for (let i = 0; i < 4; i++) {
          const left = new Float32Array(waveforms[i * 2]);
          const right = new Float32Array(waveforms[i * 2 + 1]);
          const mono = new Float32Array(left.length);
          for (let j = 0; j < left.length; j++) mono[j] = (left[j] + right[j]) / 2;
          stems[stemNames[i]] = { left, right, mono };

          const buf = audioCtx.createBuffer(2, left.length, SR);
          buf.getChannelData(0).set(left);
          buf.getChannelData(1).set(right);
          stemAudioBuffers[stemNames[i]] = buf;
        }

        // Create mix buffer
        const mixBuf = audioCtx.createBuffer(2, stems.drums.left.length, SR);
        const mixL = mixBuf.getChannelData(0);
        const mixR = mixBuf.getChannelData(1);
        for (const sn of STEMS) {
          const s = stems[sn];
          for (let i = 0; i < mixL.length; i++) {
            mixL[i] += s.left[i];
            mixR[i] += s.right[i];
          }
        }
        stemAudioBuffers['_mix'] = mixBuf;

        worker.terminate();
        resolve({ stems, stemAudioBuffers });
      } else if (e.data.msg === 'WASM_ERROR') {
        worker.terminate();
        reject(new Error('WASM execution error'));
      }
    };

    worker.postMessage({
      msg: 'LOAD_WASM',
      model: 'demucs-free-4s',
      modelBuffers: [modelBuffer],
    });

    setTimeout(() => {
      onProgress?.('Running Demucs WASM inference...', 30);
      worker.postMessage({
        msg: 'PROCESS_AUDIO',
        leftChannel,
        rightChannel,
        originalLength: leftChannel.length,
      });
    }, 1000);
  });
}

// ========== FEATURE EXTRACTION (Meyda) ==========

export function extractFeatures(stems) {
  // Meyda is loaded globally via script tag
  const Meyda = window.Meyda;
  Meyda.bufferSize = FRAME_SIZE;
  Meyda.sampleRate = SR;
  Meyda.numberOfMFCCCoefficients = 13;

  const allFrames = [];

  for (const stemName of STEMS) {
    const mono = stems[stemName].mono;
    const numFrames = Math.floor((mono.length - FRAME_SIZE) / HOP_SIZE) + 1;

    for (let i = 0; i < numFrames; i++) {
      const start = i * HOP_SIZE;
      const frame = mono.slice(start, start + FRAME_SIZE);

      let rmsVal = 0;
      for (let j = 0; j < frame.length; j++) rmsVal += frame[j] * frame[j];
      rmsVal = Math.sqrt(rmsVal / frame.length);

      if (rmsVal < SILENCE_THRESHOLD) continue;

      const features = Meyda.extract(['mfcc', 'chroma', 'spectralCentroid', 'rms'], frame);
      if (!features || !features.mfcc || !features.chroma) continue;

      allFrames.push({
        stem: stemName,
        time: round4(start / SR),
        mfcc: features.mfcc,
        chroma: features.chroma,
        centroid: features.spectralCentroid || 0,
        rms: features.rms || rmsVal,
      });
    }
  }

  return allFrames;
}

// ========== HARMONIC ANALYSIS (Essentia.js) ==========

export function detectChords(stems, duration, essentia) {
  const other = stems.other.mono;
  const bass = stems.bass.mono;
  const vocals = stems.vocals.mono;
  const len = Math.min(other.length, bass.length, vocals.length);
  const harmony = new Float32Array(len);
  for (let i = 0; i < len; i++) harmony[i] = other[i] + bass[i] + 0.5 * vocals[i];

  const numFrames = Math.floor((harmony.length - FRAME_SIZE) / HOP_SIZE) + 1;
  const hpcpFrames = [];
  const meanHPCP = new Float32Array(12);

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_SIZE;
    const frame = harmony.slice(start, start + FRAME_SIZE);
    const vecFrame = essentia.arrayToVector(frame);

    const windowed = essentia.Windowing(vecFrame);
    const spectrum = essentia.Spectrum(windowed.frame);
    const peaks = essentia.SpectralPeaks(spectrum.spectrum);
    const hpcp12 = essentia.HPCP(peaks.frequencies, peaks.magnitudes);

    const arr12 = essentia.vectorToArray(hpcp12.hpcp);
    const rotated = new Float32Array(12);
    for (let i = 0; i < 12; i++) rotated[i] = arr12[((i + 3) % 12)];
    hpcpFrames.push(rotated);

    for (let i = 0; i < 12; i++) meanHPCP[i] += arr12[i];
  }

  for (let i = 0; i < 12; i++) meanHPCP[i] /= numFrames;
  const vecMean = essentia.arrayToVector(meanHPCP);
  const keyResult = essentia.Key(vecMean);
  const keyRootName = essentiaNoteName(keyResult.key);
  const keyMode = keyResult.scale;
  const keyRoot = NOTE_NAMES.indexOf(keyRootName);
  const keyInfo = {
    key_root: keyRoot >= 0 ? keyRoot : 0,
    key_mode: keyMode,
    key_name: keyRootName + ' ' + keyMode,
  };

  // ChordsDetection
  const pcp2d = [];
  for (let f = 0; f < hpcpFrames.length; f++) {
    const aBasedArr = new Float32Array(12);
    for (let i = 0; i < 12; i++) aBasedArr[i] = hpcpFrames[f][((i + 9) % 12)];
    pcp2d.push(essentia.arrayToVector(aBasedArr));
  }

  const vecvec = new essentia.module.VectorVectorFloat();
  for (const row of pcp2d) vecvec.push_back(row);

  const chordsResult = essentia.ChordsDetection(vecvec, HOP_SIZE, SR, 2.0);
  const chordNames = [];
  for (let i = 0; i < chordsResult.chords.size(); i++) chordNames.push(chordsResult.chords.get(i));
  const chordStrengths = essentia.vectorToArray(chordsResult.strength);

  const segments = [];
  let currentChord = null;
  let currentStart = 0;
  let currentStrength = 0;
  const frameDur = HOP_SIZE / SR;

  for (let f = 0; f < chordNames.length; f++) {
    let name = chordNames[f];
    if (name === 'N' || name === '') {
      name = 'N';
    } else {
      let root, suffix;
      if (name.length >= 2 && name[1] === 'b') {
        root = essentiaNoteName(name.substring(0, 2));
        suffix = name.substring(2);
      } else if (name.length >= 2 && name[1] === '#') {
        root = name.substring(0, 2);
        suffix = name.substring(2);
      } else {
        root = name.substring(0, 1);
        suffix = name.substring(1);
      }
      if (suffix === 'm') name = root + 'min';
      else if (suffix === '' || suffix === 'M') name = root + 'maj';
      else name = root + suffix;
    }

    if (name !== currentChord) {
      if (currentChord) {
        segments.push({
          chord: currentChord,
          start: round4(currentStart),
          end: round4(f * frameDur),
          confidence: currentStrength / Math.max(1, f - currentStart / frameDur),
          dissonance: getChordDissonance(currentChord),
        });
      }
      currentChord = name;
      currentStart = f * frameDur;
      currentStrength = chordStrengths[f] || 0;
    } else {
      currentStrength += chordStrengths[f] || 0;
    }
  }
  if (currentChord) {
    segments.push({
      chord: currentChord,
      start: round4(currentStart),
      end: round4(duration),
      confidence: 0.8,
      dissonance: getChordDissonance(currentChord),
    });
  }

  let merged = mergeShort(segments, 0.5);
  merged = rejectStrays(merged);

  for (const seg of merged) {
    seg.tension = round4(computeTension(seg.chord, seg.dissonance, keyInfo.key_root));
  }

  return { chords: merged, key: keyInfo };
}

// ========== UMAP EMBEDDING ==========

export function runUMAP(frames) {
  const UMAP = window.UMAP;
  const data = frames.map(f => [...f.mfcc.slice(0, 13), ...f.chroma]);

  const umap = new UMAP.UMAP({ nComponents: 3, nNeighbors: 15, minDist: 0.1, nEpochs: 200 });
  const embedding = umap.fit(data);

  for (let d = 0; d < 3; d++) {
    let lo = Infinity, hi = -Infinity;
    for (const pt of embedding) { lo = Math.min(lo, pt[d]); hi = Math.max(hi, pt[d]); }
    const rng = hi - lo || 1;
    for (const pt of embedding) pt[d] = ((pt[d] - lo) / rng - 0.5) * 40;
  }

  for (let i = 0; i < frames.length; i++) {
    frames[i].pos = [round4(embedding[i][0]), round4(embedding[i][1]), round4(embedding[i][2])];
  }

  return frames;
}

// ========== FULL PIPELINE ==========

export async function runPipeline(file, onProgress) {
  const audioCtx = new AudioContext({ sampleRate: SR });

  // Init Essentia
  onProgress?.('Initializing Essentia.js WASM...', 0);
  const wasmModule = await window.EssentiaWASM();
  const essentia = new window.Essentia(wasmModule);

  // Step 1: Source separation
  onProgress?.('Starting source separation...', 5);
  const { stems, stemAudioBuffers } = await separateStems(file, audioCtx, onProgress);

  // Step 2: Feature extraction
  const duration = stems.drums.mono.length / SR;
  onProgress?.('Extracting features...', 95);
  const frames = extractFeatures(stems);

  // Step 3: Harmonic analysis
  onProgress?.('Analyzing harmony...', 96);
  const { chords, key } = detectChords(stems, duration, essentia);

  // Step 4: UMAP
  onProgress?.('Running UMAP embedding...', 97);
  const framedWithPos = runUMAP(frames);

  // Normalize
  let cMin = Infinity, cMax = -Infinity, rMax = 0;
  for (const f of framedWithPos) {
    cMin = Math.min(cMin, f.centroid);
    cMax = Math.max(cMax, f.centroid);
    rMax = Math.max(rMax, f.rms);
  }
  const cRange = cMax - cMin || 1;
  for (const f of framedWithPos) {
    f.centroid = (f.centroid - cMin) / cRange;
    f.rms = f.rms / (rMax || 1);
  }

  framedWithPos.sort((a, b) => a.time - b.time);

  const vizData = {
    duration: round4(duration),
    sampleRate: SR,
    stems: STEMS,
    frames: framedWithPos,
    chords,
    key,
  };

  onProgress?.('Done!', 100);

  return { vizData, stemAudioBuffers, audioCtx };
}
