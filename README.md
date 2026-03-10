# Vocal Manifold Visualizer

A browser-only application that transforms audio into an interactive 3D visualization. Upload a song, and it separates the stems, extracts acoustic features, detects chords, and projects everything into a navigable 3D manifold — all running entirely in the browser with no backend.

## Pipeline

1. **Source Separation** — Demucs v4 (WASM) splits audio into 4 stems: drums, bass, vocals, other
2. **Feature Extraction** — Meyda.js computes per-frame MFCCs (13), chroma (12), spectral centroid, and RMS energy
3. **Harmonic Analysis** — Template-based chord detection and Krumhansl-Kessler key estimation from chroma features
4. **Dimensionality Reduction** — UMAP projects 25D feature vectors (MFCCs + chroma) into 3D space
5. **Visualization** — Three.js renders the manifold with synchronized harmonic panels

## Visualization Panels

- **3D Manifold** — Points colored by stem, sized by loudness, connected by temporal trajectory lines
- **Tonnetz Grid** — Hexagonal pitch grid with Isochords-style chord shapes (triangles for triads, lines for extensions)
- **Circle of Fifths** — Highlights current chord root position
- **Tension Contour** — Color-coded timeline showing harmonic tension (tonal distance + dissonance)
- **Chord Display** — Current chord name and detected key

## Setup

```bash
cd frontend
npm install
cp node_modules/demucs-wasm/demucs_onnx_simd.* js/
```

Download the Demucs model weights (~52MB) into `frontend/models/`:
```bash
mkdir -p models
curl -L -o models/htdemucs.ort.gzipped \
  https://github.com/nicholasgasior/demucs-wasm-builds/releases/download/v1.0.0/htdemucs.ort.gz
```

## Run

```bash
python3 serve.py
```

Open **http://localhost:8080** in a modern browser (Chrome 91+, Firefox 89+, Safari 16.4+).

## Project Structure

```
frontend/
  index.html           # Complete single-page application
  serve.py             # Dev server with correct WASM MIME types
  js/
    demucs-worker.js   # Web Worker for Demucs inference
    demucs_onnx_simd.js   # Emscripten JS glue (from npm)
    demucs_onnx_simd.wasm # WASM binary (from npm)
  models/
    htdemucs.ort.gzipped  # Demucs v4 model weights (~52MB)
```

## Tech Stack

- **Demucs WASM** — Neural source separation in the browser
- **Meyda.js** — Audio feature extraction
- **umap-js** — Dimensionality reduction
- **Three.js** — 3D rendering
