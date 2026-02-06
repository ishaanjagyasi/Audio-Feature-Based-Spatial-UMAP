![Vocal Manifold Visualizer](Repo_img.png)

# Vocal Manifold Visualizer

This system transforms audio into an interactive 3D visualization by separating it into individual instrument stems using ML-based source separation, then mapping each stem's acoustic features into a shared 3D space. The result is a spatial map where you can see drums, bass, vocals, and other instruments as distinct colored clusters — revealing the "shape" of a song's structure.

## Architecture

```
[Audio File] → [Python Backend] → [Browser Frontend]
                    │
                    ├── Demucs source separation (4 stems)
                    ├── Per-stem feature extraction (MFCC + Chroma)
                    ├── UMAP 3D embedding (all stems combined)
                    └── JSON → served to frontend via HTTP
```

The Python backend does the heavy computation once per upload. The frontend is a lightweight Three.js viewer that renders pre-computed positions with accurate stem labels.

## How It Works

### 1. Source Separation (Demucs)

The uploaded audio is separated into 4 stems using Meta's [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs` model):

- **Drums** — percussive elements
- **Bass** — low-frequency harmonic content
- **Vocals** — singing, speech
- **Other** — guitars, synths, keys, everything else

The separated stem files are saved to `stems/latest/` (with the previous run kept in `stems/previous/`).

### 2. Per-Stem Feature Extraction

Each stem is analyzed independently using the same frame parameters (2048-sample windows, 512-sample hops):

- **MFCCs (13 coefficients)**: Timbral characteristics — how the human ear perceives frequency content. Effective at distinguishing vocal textures, drum hits, bass tones, etc.

- **Chroma (12 bins)**: Energy across the 12 pitch classes (C, C#, D, ... B). Captures harmonic and melodic content independent of octave.

- **Spectral Centroid**: Center of mass of the frequency spectrum — brighter sounds have higher centroids.

- **RMS Energy**: Perceived loudness per frame. Silent frames (below threshold) are filtered out.

Because features are extracted from isolated stems rather than the full mix, each frame's feature vector is "pure" — not contaminated by other instruments bleeding in.

### 3. UMAP Dimensionality Reduction

All stems' feature vectors (25D: 13 MFCCs + 12 chroma) are combined into a single dataset and projected into 3D using UMAP (Uniform Manifold Approximation and Projection).

Since each stem has distinct spectral characteristics, they naturally form **separate clusters** in the UMAP embedding:

- Drum frames cluster together (similar percussive features)
- Vocal frames cluster together (similar harmonic/formant features)
- Bass and other instruments form their own regions

Frames are sorted by time so all stems at the same moment in the song are revealed together during playback.

### 4. Visualization

| Visual Property | Mapped To | Description |
|---|---|---|
| **Position (X, Y, Z)** | UMAP(MFCC + Chroma) | Timbral/harmonic similarity — similar sounds are near each other |
| **Color** | Stem source | Drums (red-pink), Bass (orange), Vocals (cyan), Other (purple), Silence (dark gray) |
| **Size** | RMS Energy | Louder frames are larger spheres |
| **Opacity** | RMS Energy | Quieter frames are more transparent |
| **Lines** | Per-stem temporal order | Each stem has its own connecting line (no cross-stem spaghetti) |
| **Playheads** | Per-stem current position | 4 glowing playheads track each stem independently during playback |

## Setup

```bash
# Create a virtual environment
python3 -m venv backend
source backend/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Start the server (opens browser automatically)
python separate.py
```

1. Your browser opens to `http://127.0.0.1:8765`
2. Upload any audio file (wav, mp3, flac, etc.)
3. Wait for processing (Demucs separation + UMAP takes a few minutes)
4. Press **PLAY** to watch the visualization build in sync with the audio
5. Press **RESET** to replay

Upload another file anytime — stems rotate automatically (keeps current + previous).

## Interactivity

- **Auto-rotation**: Scene rotates slowly for observation from different angles
- **Manual orbit**: Click and drag to rotate the camera
- **Zoom**: Scroll to zoom in/out
- **Stem labels**: Permanent 3D labels float above each stem's cluster centroid

## Technical Stack

- **[Demucs](https://github.com/facebookresearch/demucs)**: ML source separation (PyTorch)
- **[librosa](https://librosa.org/)**: Audio feature extraction
- **[UMAP](https://umap-learn.readthedocs.io/)**: Dimensionality reduction
- **[Three.js](https://threejs.org/)**: 3D rendering and scene management
