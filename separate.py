#!/usr/bin/env python3
"""
Vocal Manifold — just run this once, then use the browser for everything.

    python separate.py

Opens your browser automatically. Upload any audio file in the browser
and the visualization builds itself.

Dependencies:
    pip install demucs librosa umap-learn numpy
"""

import base64
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks
import umap


FRAME_SIZE = 2048
HOP_SIZE = 512
STEMS = ["drums", "bass", "vocals", "other"]
SILENCE_THRESHOLD = 0.01  # noise gate: filters out quiet separation artifacts
PORT = 8765


def run_demucs(audio_path: Path, output_dir: Path) -> dict[str, Path]:
    print(f"  [1/4] Running Demucs on {audio_path.name}...")
    cmd = [
        sys.executable, "-m", "demucs",
        "-n", "htdemucs",
        "-o", str(output_dir),
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)

    track_name = audio_path.stem
    stems_dir = output_dir / "htdemucs" / track_name
    stem_paths = {}
    for stem in STEMS:
        p = stems_dir / f"{stem}.wav"
        if not p.exists():
            raise FileNotFoundError(f"Expected stem not found: {p}")
        stem_paths[stem] = p
    return stem_paths


def extract_stem_features(stem_path: Path, sr: int):
    """Extract MFCC+Chroma, centroid, and RMS from a single stem."""
    y, _ = librosa.load(stem_path, sr=sr, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP_SIZE, n_fft=FRAME_SIZE)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP_SIZE, n_fft=FRAME_SIZE)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_SIZE, n_fft=FRAME_SIZE)[0]
    rms = librosa.feature.rms(y=y, frame_length=FRAME_SIZE, hop_length=HOP_SIZE)[0]

    n = min(mfcc.shape[1], chroma.shape[1], len(centroid), len(rms))
    vectors = np.vstack([mfcc[:, :n], chroma[:, :n]]).T  # (n, 25)

    return vectors, centroid[:n], rms[:n], n


def compute_umap(vectors: np.ndarray) -> np.ndarray:
    print(f"  [4/4] UMAP on {vectors.shape[0]} frames...")
    reducer = umap.UMAP(n_components=3, min_dist=0.1, n_neighbors=15)
    raw = reducer.fit_transform(vectors)
    for d in range(3):
        col = raw[:, d]
        lo, hi = col.min(), col.max()
        rng = hi - lo if hi > lo else 1.0
        raw[:, d] = ((col - lo) / rng - 0.5) * 40.0
    return raw


# --- Chord detection via template matching ---

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 24 chord templates: 12 major + 12 minor triads as pitch-class profiles
CHORD_TEMPLATES = {}
for i, note in enumerate(NOTE_NAMES):
    # Major triad: root, major third (+4), fifth (+7)
    major = np.zeros(12)
    major[i] = 1.0
    major[(i + 4) % 12] = 1.0
    major[(i + 7) % 12] = 1.0
    CHORD_TEMPLATES[note] = major
    # Minor triad: root, minor third (+3), fifth (+7)
    minor = np.zeros(12)
    minor[i] = 1.0
    minor[(i + 3) % 12] = 1.0
    minor[(i + 7) % 12] = 1.0
    CHORD_TEMPLATES[note + "m"] = minor

# Psychoacoustic dissonance weights per interval (semitones 0-11), Plomp-Levelt inspired
# 0=unison, 1=m2, 2=M2, 3=m3, 4=M3, 5=P4, 6=tritone, 7=P5, 8=m6, 9=M6, 10=m7, 11=M7
INTERVAL_DISSONANCE = np.array([
    0.0,   # unison
    1.0,   # minor 2nd (most dissonant)
    0.5,   # major 2nd
    0.3,   # minor 3rd
    0.2,   # major 3rd
    0.1,   # perfect 4th
    0.9,   # tritone
    0.05,  # perfect 5th
    0.3,   # minor 6th
    0.2,   # major 6th
    0.5,   # minor 7th
    0.7,   # major 7th
])


def detect_chord_onsets(chroma: np.ndarray, sr: int, hop_length: int,
                        min_dur: float = 0.4) -> list[int]:
    """Harmonic Change Detection Function: cosine distance between successive
    smoothed chroma frames. Peaks = chord change points."""
    n_frames = chroma.shape[1]

    # L2-normalize raw chroma first so we work with pitch-class distributions
    norms_raw = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms_raw[norms_raw < 1e-6] = 1.0
    chroma_norm = chroma / norms_raw

    # Smooth chroma with a ~0.15s window before computing flux
    sw = max(3, int(0.15 * sr / hop_length)) | 1  # ensure odd
    kernel = np.ones(sw) / sw
    chroma_s = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=chroma_norm
    )
    # Re-normalize after smoothing
    norms = np.linalg.norm(chroma_s, axis=0, keepdims=True)
    norms[norms < 1e-6] = 1.0
    chroma_s /= norms

    # Cosine distance between successive frames
    hcdf = np.zeros(n_frames)
    for i in range(1, n_frames):
        dot = np.dot(chroma_s[:, i], chroma_s[:, i - 1])
        hcdf[i] = 1.0 - np.clip(dot, -1.0, 1.0)

    # Smooth the HCDF itself to avoid spurious micro-peaks
    hcdf_smooth = np.convolve(hcdf, np.ones(7) / 7, mode="same")

    # Peak-pick with minimum distance = min_dur in frames
    min_dist = max(1, int(min_dur * sr / hop_length))
    # Adaptive threshold: mean + 1 std of the HCDF
    threshold = float(np.mean(hcdf_smooth) + np.std(hcdf_smooth))
    peaks, _ = find_peaks(hcdf_smooth, distance=min_dist, height=threshold)

    # Always include frame 0 as first onset
    onsets = [0] + sorted(peaks.tolist())
    return onsets


def detect_chords(chroma: np.ndarray, sr: int, hop_length: int) -> list[dict]:
    """Onset-based chord detection: find chord boundaries via HCDF, then
    classify each segment by aggregating chroma and template matching."""
    n_frames = chroma.shape[1]
    template_names = list(CHORD_TEMPLATES.keys())
    template_matrix = np.array([CHORD_TEMPLATES[n] for n in template_names])
    t_norms = np.linalg.norm(template_matrix, axis=1, keepdims=True)
    t_norms[t_norms < 1e-6] = 1.0
    template_normed = template_matrix / t_norms

    onsets = detect_chord_onsets(chroma, sr, hop_length)
    # Add end-of-track as a sentinel
    boundaries = onsets + [n_frames]

    segments = []
    for k in range(len(boundaries) - 1):
        start_f = boundaries[k]
        end_f = boundaries[k + 1]
        if end_f <= start_f:
            continue

        # Aggregate chroma across the segment
        seg_chroma = chroma[:, start_f:end_f].mean(axis=1)
        norm = np.linalg.norm(seg_chroma)
        if norm < 1e-6:
            chord_name = "N"
            confidence = 0.0
        else:
            seg_normed = seg_chroma / norm
            sims = template_normed @ seg_normed
            best = int(np.argmax(sims))
            chord_name = template_names[best]
            confidence = round(float(sims[best]), 3)

        start_time = round(float(start_f * hop_length / sr), 3)
        end_time = round(float(end_f * hop_length / sr), 3)
        segments.append({
            "chord": chord_name,
            "start": start_time,
            "end": end_time,
            "confidence": confidence,
        })

    return segments


def compute_dissonance_per_chord(chroma: np.ndarray, chords: list[dict],
                                 sr: int, hop_length: int) -> list[dict]:
    """Compute one dissonance value per chord segment by aggregating chroma
    across the segment and applying Plomp-Levelt interval weights.
    This produces stable values that change only when the chord changes."""
    result = []

    for seg in chords:
        start_f = int(round(seg["start"] * sr / hop_length))
        end_f = int(round(seg["end"] * sr / hop_length))
        end_f = min(end_f, chroma.shape[1])

        if end_f <= start_f:
            result.append({
                "start": seg["start"],
                "end": seg["end"],
                "chord": seg["chord"],
                "value": 0.0,
            })
            continue

        # Average the chroma across the whole segment → one pitch-class profile
        seg_chroma = chroma[:, start_f:end_f].mean(axis=1)

        # Compute dissonance from the aggregated profile
        score = 0.0
        for a in range(12):
            for b in range(a + 1, 12):
                interval = (b - a) % 12
                score += seg_chroma[a] * seg_chroma[b] * INTERVAL_DISSONANCE[interval]

        result.append({
            "start": seg["start"],
            "end": seg["end"],
            "chord": seg["chord"],
            "value": score,
        })

    # Normalize using 95th percentile
    if result:
        vals = np.array([r["value"] for r in result])
        p95 = np.percentile(vals, 95) if len(vals) > 0 else 1.0
        if p95 > 0:
            vals /= p95
        vals = np.clip(vals, 0.0, 1.0)
        for i, r in enumerate(result):
            r["value"] = round(float(vals[i]), 4)

    return result


def analyze_harmony(stem_paths: dict, sr: int) -> tuple[list[dict], list[dict]]:
    """Run chord detection + dissonance on combined other+bass stems."""
    print("  [*] Harmonic analysis (other + bass)...")
    y_other, _ = librosa.load(stem_paths["other"], sr=sr, mono=True)
    y_bass, _ = librosa.load(stem_paths["bass"], sr=sr, mono=True)

    # Mix to same length
    min_len = min(len(y_other), len(y_bass))
    y_mix = y_other[:min_len] + y_bass[:min_len]

    # chroma_cqt: CQT-based chromagram, good for harmonic content
    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr, hop_length=HOP_SIZE)

    chords = detect_chords(chroma, sr, HOP_SIZE)
    dissonance = compute_dissonance_per_chord(chroma, chords, sr, HOP_SIZE)

    print(f"    {len(chords)} chord segments, {len(dissonance)} dissonance entries")
    return chords, dissonance


def process_audio(audio_path: Path, sr: int = 44100) -> dict:
    # 1. Separate with Demucs — rotate stems: latest → previous, delete old previous
    stems_root = Path(__file__).parent / "stems"
    stems_root.mkdir(exist_ok=True)
    prev_dir = stems_root / "previous"
    latest_dir = stems_root / "latest"

    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    if latest_dir.exists():
        latest_dir.rename(prev_dir)

    stem_paths = run_demucs(audio_path, latest_dir)

    # 2. Extract features from each stem separately
    print("  [2/4] Extracting features per stem...")
    all_vectors = []
    all_centroids = []
    all_rms = []
    all_labels = []
    all_times = []

    for stem_name in STEMS:
        print(f"    - {stem_name}...")
        vectors, centroid, rms, n = extract_stem_features(stem_paths[stem_name], sr)

        # Skip silent frames (RMS below threshold) for this stem
        for i in range(n):
            if rms[i] > SILENCE_THRESHOLD:
                all_vectors.append(vectors[i])
                all_centroids.append(centroid[i])
                all_rms.append(rms[i])
                all_labels.append(stem_name)
                all_times.append(round(float(i * HOP_SIZE / sr), 4))

    all_vectors = np.array(all_vectors)
    all_centroids = np.array(all_centroids)
    all_rms = np.array(all_rms)

    # Run harmonic analysis on other + bass stems
    chords, dissonance = analyze_harmony(stem_paths, sr)

    print(f"  [3/4] {len(all_vectors)} active frames across all stems")

    # Normalize centroid and RMS globally
    c_min, c_max = all_centroids.min(), all_centroids.max()
    c_range = c_max - c_min if c_max > c_min else 1.0
    centroid_norm = (all_centroids - c_min) / c_range

    r_max = all_rms.max() if all_rms.max() > 0 else 1.0
    rms_norm = all_rms / r_max

    # 3. Run UMAP on all stems combined
    positions = compute_umap(all_vectors)

    duration = librosa.get_duration(path=str(audio_path))

    # 4. Build output — sort by time so all stems appear together during playback
    frame_data = []
    for i in range(len(all_vectors)):
        frame_data.append({
            "pos": [round(float(positions[i, 0]), 3),
                    round(float(positions[i, 1]), 3),
                    round(float(positions[i, 2]), 3)],
            "stem": all_labels[i],
            "time": all_times[i],
            "centroid": round(float(centroid_norm[i]), 4),
            "rms": round(float(rms_norm[i]), 4),
        })

    # Sort by time so frames from all stems at the same moment appear together
    frame_data.sort(key=lambda f: f["time"])
    frames = frame_data

    return {
        "duration": round(float(duration), 2),
        "sampleRate": sr,
        "stems": STEMS,
        "frames": frames,
        "chords": chords,
        "dissonance": dissonance,
    }


class VizHandler(http.server.BaseHTTPRequestHandler):
    html_path = None
    stem_paths = {}  # populated after processing, e.g. {"drums": Path(...), ...}

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self._serve_file(self.html_path, "text/html")
        elif self.path.startswith("/stem/"):
            stem_name = self.path[6:]  # e.g. "drums"
            if stem_name in self.stem_paths:
                self._serve_file(self.stem_paths[stem_name], "audio/wav")
            else:
                self.send_error(404, f"Stem '{stem_name}' not found")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/process":
            self.send_error(404)
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self.send_error(400, "Expected multipart/form-data")
            return

        # Parse boundary from Content-Type header
        boundary = None
        for part in content_type.split(";"):
            part = part.strip()
            if part.startswith("boundary="):
                boundary = part.split("=", 1)[1].strip('"')
        if not boundary:
            self.send_error(400, "No boundary in Content-Type")
            return

        # Read full body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        # Extract file data from multipart body
        file_data, filename = self._parse_multipart(body, boundary)
        if file_data is None:
            self._send_json({"error": "No file found in upload"}, 400)
            return

        suffix = Path(filename).suffix or ".wav"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(file_data)
        tmp.close()
        tmp_path = Path(tmp.name)

        print(f"\nProcessing: {filename}")
        try:
            result = process_audio(tmp_path)
            # Store stem paths so /stem/<name> routes work
            stems_latest = Path(__file__).parent / "stems" / "latest"
            for stem in STEMS:
                # Find the stem wav inside the htdemucs output
                stem_files = list(stems_latest.rglob(f"{stem}.wav"))
                if stem_files:
                    VizHandler.stem_paths[stem] = stem_files[0]

            with open(tmp_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("ascii")

            mime = {
                ".wav": "audio/wav", ".mp3": "audio/mpeg",
                ".ogg": "audio/ogg", ".flac": "audio/flac",
                ".m4a": "audio/mp4", ".aac": "audio/aac",
            }.get(suffix.lower(), "audio/wav")

            result["audioDataUri"] = f"data:{mime};base64,{audio_b64}"
            print(f"Done! {len(result['frames'])} frames.\n")
            self._send_json(result)
        except Exception as e:
            print(f"Error: {e}")
            self._send_json({"error": str(e)}, 500)
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def _parse_multipart(body: bytes, boundary: str):
        """Extract file data and filename from multipart form body."""
        delimiter = f"--{boundary}".encode()
        parts = body.split(delimiter)
        for part in parts:
            if b"Content-Disposition" not in part:
                continue
            # Split headers from content at double newline
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            headers_raw = part[:header_end].decode("utf-8", errors="replace")
            content = part[header_end + 4:]
            # Strip trailing \r\n before next boundary
            if content.endswith(b"\r\n"):
                content = content[:-2]
            # Extract filename
            if 'name="audio"' in headers_raw or "name=audio" in headers_raw:
                filename = "upload.wav"
                if 'filename="' in headers_raw:
                    start = headers_raw.index('filename="') + 10
                    end = headers_raw.index('"', start)
                    filename = headers_raw[start:end]
                return content, filename
        return None, None

    def _serve_file(self, file_path, content_type):
        try:
            import os
            file_size = os.path.getsize(file_path)
        except (FileNotFoundError, OSError):
            self.send_error(404)
            return

        # Support Range requests so browsers can seek in audio files
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            ranges = range_header[6:].split("-")
            start = int(ranges[0]) if ranges[0] else 0
            end = int(ranges[1]) if ranges[1] else file_size - 1
            end = min(end, file_size - 1)
            length = end - start + 1

            with open(file_path, "rb") as f:
                f.seek(start)
                content = f.read(length)

            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", length)
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(content)
        else:
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", file_size)
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(content)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # quiet


def main():
    html_path = (Path(__file__).parent / "vocal-manifold.html").resolve()
    if not html_path.exists():
        print(f"Error: {html_path} not found", file=sys.stderr)
        sys.exit(1)

    VizHandler.html_path = html_path
    server = http.server.HTTPServer(("127.0.0.1", PORT), VizHandler)

    url = f"http://127.0.0.1:{PORT}"
    print(f"Vocal Manifold server running at {url}")
    print("Upload an audio file in the browser. Press Ctrl+C to stop.\n")

    threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
