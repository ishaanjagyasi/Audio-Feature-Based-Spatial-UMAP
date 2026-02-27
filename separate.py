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


import umap
import essentia.standard as es_std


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


# --- Chord detection via Essentia HPCP + ChordsDetection ---

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Dissonance scores per chord type (0 = very consonant, 1 = very dissonant)
CHORD_DISSONANCE = {
    'maj': 0.1, 'min': 0.15, 'sus4': 0.2, 'sus2': 0.2,
    'maj7': 0.35, 'dom7': 0.4, '7': 0.4, 'min7': 0.45,
    'aug': 0.6, 'dim': 0.65, 'min7b5': 0.75, 'dim7': 0.85,
}


# Circle of fifths position for each pitch class (C=0, G=1, D=2, ...)
COF_POSITION = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]  # chromatic index → CoF position


def compute_tonal_distance(chord_root_idx: int, key_root: int) -> float:
    """Compute tonal distance between chord root and key root on the CoF.

    Returns a value in [0, 1] where 0 = same position, 1 = tritone (max distance).
    """
    cof_chord = COF_POSITION[chord_root_idx]
    cof_key = COF_POSITION[key_root]
    steps = abs(cof_chord - cof_key)
    steps = min(steps, 12 - steps)  # shortest path around circle
    return steps / 6.0  # max distance is 6 (tritone)


def compute_tension(chord_name: str, dissonance: float, key_root: int) -> float:
    """Compute tension score combining intrinsic dissonance and tonal distance.

    Returns a value in [0, 1].
    """
    if chord_name == "N":
        return 0.3  # neutral

    parsed = parse_chord_root(chord_name)
    if parsed is None:
        return 0.5

    root_idx = parsed
    tonal_dist = compute_tonal_distance(root_idx, key_root)
    return 0.5 * dissonance + 0.5 * tonal_dist


def parse_chord_root(chord_name: str) -> int | None:
    """Extract the root pitch class index from a chord name like 'C#min7'."""
    if not chord_name or chord_name == "N":
        return None
    if len(chord_name) > 1 and chord_name[1] == '#':
        root = chord_name[:2]
    else:
        root = chord_name[:1]
    try:
        return NOTE_NAMES.index(root)
    except ValueError:
        return None


def get_chord_dissonance(chord_name: str) -> float:
    """Parse chord name (e.g. 'C#min7') and return its dissonance score."""
    if chord_name == "N":
        return 0.5  # neutral for no-chord
    # Try longest suffix first to match 'min7b5' before 'min7' before 'min'
    for suffix in sorted(CHORD_DISSONANCE.keys(), key=len, reverse=True):
        if chord_name.endswith(suffix):
            return CHORD_DISSONANCE[suffix]
    return 0.5  # fallback


def compute_hpcp(y: np.ndarray, sr: int, hop_length: int, size: int = 12) -> np.ndarray:
    """Compute HPCP chromagram using Essentia (replaces buggy HCQT chroma).

    Returns:
        (n_frames, size) array with C-based indexing (index 0 = C).
    """
    audio = y.astype(np.float32)
    windowing = es_std.Windowing(type='blackmanharris62')
    spectrum = es_std.Spectrum()
    spectral_peaks = es_std.SpectralPeaks(
        orderBy='magnitude', magnitudeThreshold=0.00001,
        minFrequency=20, maxFrequency=3500, maxPeaks=60
    )
    hpcp_algo = es_std.HPCP(
        size=size, harmonics=4,
        minFrequency=20, maxFrequency=3500,
        normalized='unitMax', referenceFrequency=440.0
    )

    frames = []
    for frame in es_std.FrameGenerator(audio, frameSize=4096, hopSize=hop_length,
                                        startFromZero=True):
        spec = spectrum(windowing(frame))
        freqs, mags = spectral_peaks(spec)
        frames.append(hpcp_algo(freqs, mags))

    hpcp = np.array(frames)  # (n_frames, size)

    # Essentia HPCP index 0 = A; rotate to C-based indexing (index 0 = C)
    # C is at index 3 in A-based HPCP, so shift LEFT by 3 (negative)
    c_shift = -((size // 12) * 3)  # -3 for size=12, -9 for size=36
    return np.roll(hpcp, shift=c_shift, axis=1)


def estimate_key_essentia(y: np.ndarray, sr: int, hop_length: int) -> dict:
    """Estimate the global key using Essentia's Key algorithm with bgate profile.

    Returns:
        dict with key_root (0-11), key_mode, key_name
    """
    hpcp_36 = compute_hpcp(y, sr, hop_length, size=36)
    mean_hpcp = np.mean(hpcp_36, axis=0).astype(np.float32)

    if np.linalg.norm(mean_hpcp) < 1e-6:
        return {"key_root": 0, "key_mode": "major", "key_name": "C major"}

    key_algo = es_std.Key(profileType='bgate', pcpSize=36,
                          usePolyphony=True, useThreeChords=True)
    key_name, scale, strength, _ = key_algo(mean_hpcp)

    # Map Essentia key name (may use flats) to C-based root index
    KEY_MAP = {
        'C': 0, 'C#': 1, 'D': 2, 'Eb': 3, 'E': 4, 'F': 5,
        'F#': 6, 'G': 7, 'Ab': 8, 'A': 9, 'Bb': 10, 'B': 11
    }
    key_root = KEY_MAP.get(key_name, 0)

    return {
        "key_root": key_root,
        "key_mode": scale,
        "key_name": f"{NOTE_NAMES[key_root]} {scale}",
    }


def detect_chords_essentia(hpcp: np.ndarray, sr: int, hop_length: int) -> list[dict]:
    """Detect chords using Essentia's ChordsDetection algorithm.

    Args:
        hpcp: (n_frames, 12) HPCP matrix (C-based indexing, from compute_hpcp)
        sr: sample rate
        hop_length: hop size used to compute HPCP

    Returns:
        list of chord segment dicts
    """
    # Essentia ChordsDetection expects HPCP with A-based indexing (undo our C→A rotation)
    hpcp_a_based = np.roll(hpcp, shift=3, axis=1).astype(np.float32)

    chords_algo = es_std.ChordsDetection(hopSize=hop_length, sampleRate=float(sr),
                                          windowSize=2.0)
    chord_labels, chord_strengths = chords_algo(hpcp_a_based)

    # Essentia uses flats (Bb, Eb, Ab); convert to sharps for frontend compatibility
    FLAT_TO_SHARP = {'Bb': 'A#', 'Eb': 'D#', 'Ab': 'G#'}
    # Essentia outputs 'C' for major, 'Cm' for minor; convert to 'Cmaj'/'Cmin'
    def convert_chord_name(name):
        if name == 'N' or name == '':
            return 'N'
        # Check if minor (ends with 'm')
        if name.endswith('m'):
            root = name[:-1]
            root = FLAT_TO_SHARP.get(root, root)
            return root + 'min'
        else:
            root = name
            root = FLAT_TO_SHARP.get(root, root)
            return root + 'maj'

    # Convert frame-level labels to segments (merge consecutive same-chord frames)
    segments = []
    current_chord = None
    start_frame = 0

    for i, (label, strength) in enumerate(zip(chord_labels, chord_strengths)):
        chord_name = convert_chord_name(label)
        if chord_name != current_chord:
            if current_chord is not None and current_chord != 'N':
                segments.append({
                    "chord": current_chord,
                    "start": round(start_frame * hop_length / sr, 3),
                    "end": round(i * hop_length / sr, 3),
                    "confidence": round(float(np.mean(
                        chord_strengths[start_frame:i])), 3),
                    "dissonance": get_chord_dissonance(current_chord),
                })
            current_chord = chord_name
            start_frame = i

    # Last segment
    if current_chord is not None and current_chord != 'N':
        segments.append({
            "chord": current_chord,
            "start": round(start_frame * hop_length / sr, 3),
            "end": round(len(chord_labels) * hop_length / sr, 3),
            "confidence": round(float(np.mean(
                chord_strengths[start_frame:])), 3),
            "dissonance": get_chord_dissonance(current_chord),
        })

    return segments


def merge_short_segments(segments: list[dict], min_duration: float = 0.5) -> list[dict]:
    """Merge segments shorter than min_duration into their longer neighbor."""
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
                # Pick the longer neighbor to absorb this segment
                left_dur = (merged[i - 1]["end"] - merged[i - 1]["start"]) if i > 0 else -1
                right_dur = (merged[i + 1]["end"] - merged[i + 1]["start"]) if i < len(merged) - 1 else -1

                if left_dur >= right_dur and left_dur >= 0:
                    merged[i - 1]["end"] = merged[i]["end"]
                    merged.pop(i)
                elif right_dur >= 0:
                    merged[i + 1]["start"] = merged[i]["start"]
                    merged.pop(i)
                break

    return merged


def reject_strays(segments: list[dict], confidence_threshold: float = 0.7) -> list[dict]:
    """Remove isolated short chords that differ from both neighbors."""
    if len(segments) < 3:
        return segments

    result = list(segments)
    changed = True
    while changed:
        changed = False
        i = 1
        while i < len(result) - 1:
            prev_chord = result[i - 1]["chord"]
            curr_chord = result[i]["chord"]
            next_chord = result[i + 1]["chord"]
            curr_conf = result[i].get("confidence", 1.0)
            curr_dur = result[i]["end"] - result[i]["start"]

            # Pattern 1: A-B-A where B differs and is short or low confidence
            if (prev_chord == next_chord and curr_chord != prev_chord and
                    (curr_conf < confidence_threshold or curr_dur < 1.0)):
                result[i - 1]["end"] = result[i + 1]["end"]
                result.pop(i)
                result.pop(i)
                changed = True
                continue

            # Pattern 2: B differs from both neighbors and is short
            if (curr_chord != prev_chord and curr_chord != next_chord and
                    curr_dur < 0.8):
                # Absorb into the longer neighbor
                prev_dur = result[i - 1]["end"] - result[i - 1]["start"]
                next_dur = result[i + 1]["end"] - result[i + 1]["start"]
                if prev_dur >= next_dur:
                    result[i - 1]["end"] = result[i]["end"]
                else:
                    result[i + 1]["start"] = result[i]["start"]
                result.pop(i)
                changed = True
                continue

            i += 1


    return result


def analyze_harmony(stem_paths: dict, sr: int = 44100) -> tuple[list[dict], dict]:
    """Run harmonic analysis using Essentia HPCP + ChordsDetection + Key.

    Uses other + bass + vocals stems for richer harmonic content.

    Returns:
        (segments, key_info) where key_info = {"key_root": int, "key_mode": str, "key_name": str}
    """
    print("  [*] Harmonic analysis (other + bass + vocals stems)...")

    y_other, _ = librosa.load(stem_paths["other"], sr=sr, mono=True)
    y_bass, _ = librosa.load(stem_paths["bass"], sr=sr, mono=True)
    y_vocals, _ = librosa.load(stem_paths["vocals"], sr=sr, mono=True)

    # Mix other + bass + vocals (pad to same length)
    max_len = max(len(y_other), len(y_bass), len(y_vocals))
    if len(y_other) < max_len:
        y_other = np.pad(y_other, (0, max_len - len(y_other)))
    if len(y_bass) < max_len:
        y_bass = np.pad(y_bass, (0, max_len - len(y_bass)))
    if len(y_vocals) < max_len:
        y_vocals = np.pad(y_vocals, (0, max_len - len(y_vocals)))
    y_harmony = y_other + y_bass + 0.5 * y_vocals  # vocals at lower weight

    print("    Computing HPCP chroma (Essentia)...")
    hpcp_12 = compute_hpcp(y_harmony, sr, HOP_SIZE, size=12)

    print("    Estimating key (Essentia)...")
    key_info = estimate_key_essentia(y_harmony, sr, HOP_SIZE)
    print(f"    Estimated key: {key_info['key_name']}")

    print("    Detecting chords (Essentia ChordsDetection)...")
    segments = detect_chords_essentia(hpcp_12, sr, HOP_SIZE)
    print(f"    Initial: {len(segments)} segments")

    print("    Merging short segments...")
    segments = merge_short_segments(segments, min_duration=0.5)
    print(f"    After duration merge: {len(segments)} segments")

    print("    Rejecting stray chords...")
    segments = reject_strays(segments, confidence_threshold=0.7)
    print(f"    After stray rejection: {len(segments)} segments")


    # Add tension score to each segment
    print("    Computing tension scores...")
    for seg in segments:
        seg["tension"] = round(
            compute_tension(seg["chord"], seg["dissonance"], key_info["key_root"]),
            3,
        )

    return segments, key_info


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
    chords, key_info = analyze_harmony(stem_paths)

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
        "key": key_info,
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
