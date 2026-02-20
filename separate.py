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
import scipy.ndimage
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


# --- Chord detection via HCQT + Onset Detection ---

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 132 chord templates: 12 roots × 11 chord types
CHORD_TYPES = {
    'maj':     [0, 4, 7],
    'min':     [0, 3, 7],
    'dim':     [0, 3, 6],
    'aug':     [0, 4, 8],
    'dom7':    [0, 4, 7, 10],
    'maj7':    [0, 4, 7, 11],
    'min7':    [0, 3, 7, 10],
    '7':       [0, 4, 7, 10],
    'sus4':    [0, 5, 7],
    'sus2':    [0, 2, 7],
    'min7b5':  [0, 3, 6, 10],
    'dim7':    [0, 3, 6, 9],
}

CHORD_TEMPLATES = {}
for i, note in enumerate(NOTE_NAMES):
    for chord_type, intervals in CHORD_TYPES.items():
        t = np.zeros(12)
        for iv in intervals:
            t[(i + iv) % 12] = 1.0
        CHORD_TEMPLATES[note + chord_type] = t


def compute_hcqt_chroma(y: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """Compute chroma from Harmonic CQT — CQT at multiple harmonic partials."""
    harmonics = (1, 2, 3, 4, 5)
    weights = np.array([1.0, 0.5, 0.33, 0.25, 0.2])
    chroma_sum = None

    for h, w in zip(harmonics, weights):
        C = np.abs(librosa.cqt(
            y=y, sr=sr, hop_length=hop_length,
            fmin=librosa.note_to_hz("C1") * h,
            n_bins=12 * 6,
            bins_per_octave=12,
        ))
        chroma_h = np.zeros((12, C.shape[1]))
        for b in range(C.shape[0]):
            chroma_h[b % 12] += C[b]
        if chroma_sum is None:
            chroma_sum = w * chroma_h
        else:
            n = min(chroma_sum.shape[1], chroma_h.shape[1])
            chroma_sum = chroma_sum[:, :n] + w * chroma_h[:, :n]

    return chroma_sum


def detect_chord_onsets(chroma: np.ndarray, sr: int, hop_length: int, min_dur: float = 0.4) -> list[int]:
    """Detect chord onsets via Harmonic Change Detection Function."""
    n_frames = chroma.shape[1]

    norms_raw = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms_raw[norms_raw < 1e-6] = 1.0
    chroma_norm = chroma / norms_raw

    sw = max(3, int(0.15 * sr / hop_length)) | 1
    kernel = np.ones(sw) / sw
    chroma_s = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=chroma_norm
    )
    norms = np.linalg.norm(chroma_s, axis=0, keepdims=True)
    norms[norms < 1e-6] = 1.0
    chroma_s /= norms

    hcdf = np.zeros(n_frames)
    for i in range(1, n_frames):
        dot = np.dot(chroma_s[:, i], chroma_s[:, i - 1])
        hcdf[i] = 1.0 - np.clip(dot, -1.0, 1.0)

    hcdf_smooth = np.convolve(hcdf, np.ones(7) / 7, mode="same")

    min_dist = max(1, int(min_dur * sr / hop_length))
    threshold = float(np.mean(hcdf_smooth) + np.std(hcdf_smooth))
    peaks, _ = find_peaks(hcdf_smooth, distance=min_dist, height=threshold)

    onsets = [0] + sorted(peaks.tolist())
    return onsets


def detect_chords(chroma: np.ndarray, sr: int, hop_length: int) -> list[dict]:
    """Onset-based chord detection: segment at onsets, classify each segment."""
    n_frames = chroma.shape[1]
    template_names = list(CHORD_TEMPLATES.keys())
    template_matrix = np.array([CHORD_TEMPLATES[n] for n in template_names])
    t_norms = np.linalg.norm(template_matrix, axis=1, keepdims=True)
    t_norms[t_norms < 1e-6] = 1.0
    template_normed = template_matrix / t_norms

    onsets = detect_chord_onsets(chroma, sr, hop_length)
    boundaries = onsets + [n_frames]

    segments = []
    for k in range(len(boundaries) - 1):
        start_f = boundaries[k]
        end_f = boundaries[k + 1]
        if end_f <= start_f:
            continue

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


def merge_short_segments(segments: list[dict], min_duration: float = 0.3) -> list[dict]:
    """Merge segments shorter than min_duration with their most similar neighbor."""
    if not segments:
        return segments

    merged = list(segments)
    changed = True

    while changed:
        changed = False
        for i in range(len(merged)):
            duration = merged[i]["end"] - merged[i]["start"]
            if duration < min_duration:
                changed = True
                # Find best neighbor to merge with
                best_neighbor = -1
                if i > 0:
                    best_neighbor = i - 1
                elif i < len(merged) - 1:
                    best_neighbor = i + 1

                if best_neighbor >= 0:
                    if best_neighbor < i:
                        # Merge into left neighbor
                        merged[best_neighbor]["end"] = merged[i]["end"]
                    else:
                        # Merge into right neighbor
                        merged[best_neighbor]["start"] = merged[i]["start"]

                    merged.pop(i)
                break

    return merged


def reject_strays(segments: list[dict], confidence_threshold: float = 0.85) -> list[dict]:
    """
    Remove isolated chords that differ from neighbors if confidence is low.
    Replace with neighbor chord if segment[i-1] == segment[i+1] but segment[i] differs.
    """
    if len(segments) < 3:
        return segments

    result = list(segments)
    i = 1
    while i < len(result) - 1:
        prev_chord = result[i - 1]["chord"]
        curr_chord = result[i]["chord"]
        next_chord = result[i + 1]["chord"]
        curr_confidence = result[i].get("confidence", 1.0)

        # Check stray pattern: prev == next, curr != prev, and low confidence
        if (prev_chord == next_chord and
            curr_chord != prev_chord and
            curr_confidence < confidence_threshold):

            # Merge all three into one segment with prev_chord
            result[i - 1]["end"] = result[i + 1]["end"]
            result[i - 1]["chord"] = prev_chord
            result.pop(i)
            result.pop(i)  # Remove both curr and next
        else:
            i += 1

    return result


def analyze_harmony(stem_paths: dict, sr: int = 44100) -> list[dict]:
    """Run harmonic analysis using HCQT + onset detection."""
    print("  [*] Harmonic analysis (other + bass)...")

    y_other, _ = librosa.load(stem_paths["other"], sr=sr, mono=True)
    y_bass, _ = librosa.load(stem_paths["bass"], sr=sr, mono=True)

    min_audio_len = min(len(y_other), len(y_bass))
    y_other = y_other[:min_audio_len]
    y_bass = y_bass[:min_audio_len]

    print("    Computing HCQT chroma...")
    chroma_other = compute_hcqt_chroma(y_other, sr, HOP_SIZE)
    chroma_bass = compute_hcqt_chroma(y_bass, sr, HOP_SIZE)

    min_chroma_len = min(chroma_other.shape[1], chroma_bass.shape[1])
    chroma_other = chroma_other[:, :min_chroma_len]
    chroma_bass = chroma_bass[:, :min_chroma_len]

    chroma = 0.7 * chroma_other + 0.3 * chroma_bass

    print("    Detecting chord onsets...")
    segments = detect_chords(chroma, sr, HOP_SIZE)
    print(f"    Initial: {len(segments)} segments")

    print("    Merging short segments...")
    segments = merge_short_segments(segments, min_duration=0.3)
    print(f"    After duration merge: {len(segments)} segments")

    print("    Rejecting stray chords...")
    segments = reject_strays(segments, confidence_threshold=0.85)
    print(f"    After stray rejection: {len(segments)} segments")

    return segments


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
    chords = analyze_harmony(stem_paths)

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
        elif self.path.startswith("/mix-stems/"):
            # e.g. "/mix-stems/drums,vocals,bass"
            stems_str = self.path[11:]
            stem_names = [s.strip() for s in stems_str.split(",")]
            self._serve_mixed_stems(stem_names, "audio/wav")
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

    def _serve_mixed_stems(self, stem_names: list, content_type: str):
        """Load and mix multiple stems, serve as audio."""
        try:
            # Load all requested stems
            audio_data = None
            sr = 44100
            for stem_name in stem_names:
                if stem_name not in self.stem_paths:
                    self.send_error(404, f"Stem '{stem_name}' not found")
                    return

                y, _ = librosa.load(str(self.stem_paths[stem_name]), sr=sr, mono=True)
                if audio_data is None:
                    audio_data = y
                else:
                    # Pad to same length
                    min_len = min(len(audio_data), len(y))
                    audio_data = audio_data[:min_len] + y[:min_len]

            if audio_data is None:
                self.send_error(400, "No audio data")
                return

            # Convert to WAV bytes
            import soundfile as sf
            import io
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, audio_data, sr, format='WAV')
            wav_bytes = wav_buffer.getvalue()

            # Send as streaming audio
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", len(wav_bytes))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(wav_bytes)
        except Exception as e:
            print(f"Error mixing stems: {e}")
            self.send_error(500, str(e))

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
