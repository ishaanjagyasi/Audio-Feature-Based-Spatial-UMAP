"""
Harmonic Analysis Pipeline for Demucs Stems
Estimates chords from 'other' and 'bass' stems.

Uses CQT-based chroma on both stems with HPSS cleanup on 'other',
monophonic pitch tracking on bass for root estimation,
and template matching + HMM smoothing for chord decoding.
"""

import numpy as np
import librosa
import scipy.ndimage
from itertools import product as iter_product


# --- CONFIG ---
SR = 22050
HOP = 2048
N_OCTAVES = 7
BINS_PER_OCTAVE = 36  # 3x oversampling for cleaner chroma


# --- CHROMA EXTRACTION ---

def extract_chroma_other(path, sr=SR, hop=HOP):
    """Clean chroma from 'other' stem: HPSS + CQT + non-local filtering."""
    y, _ = librosa.load(path, sr=sr)
    y_harm = librosa.effects.harmonic(y=y, margin=8)
    chroma = librosa.feature.chroma_cqt(
        y=y_harm, sr=sr, hop_length=hop,
        bins_per_octave=BINS_PER_OCTAVE, n_octaves=N_OCTAVES
    )
    # non-local filtering to remove transient artifacts
    chroma = np.minimum(
        chroma,
        librosa.decompose.nn_filter(chroma, aggregate=np.median, metric='cosine')
    )
    # temporal smoothing
    chroma = scipy.ndimage.median_filter(chroma, size=(1, 9))
    return chroma


def extract_chroma_bass(path, sr=SR, hop=HOP):
    """Chroma from bass stem. Lower octave range, no HPSS needed."""
    y, _ = librosa.load(path, sr=sr)
    chroma = librosa.feature.chroma_cqt(
        y=y, sr=sr, hop_length=hop,
        bins_per_octave=BINS_PER_OCTAVE, n_octaves=5,
        fmin=librosa.note_to_hz('C1')
    )
    chroma = scipy.ndimage.median_filter(chroma, size=(1, 5))
    return chroma


def estimate_bass_root(path, sr=SR, hop=HOP):
    """Estimate bass root per frame using pYIN pitch tracking."""
    y, _ = librosa.load(path, sr=sr)
    f0, voiced, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz('C1'),
        fmax=librosa.note_to_hz('C4'),
        sr=sr, hop_length=hop
    )
    # convert f0 to pitch class (0-11), NaN where unvoiced
    root = np.full_like(f0, np.nan)
    mask = voiced & ~np.isnan(f0)
    root[mask] = np.round(12 * np.log2(f0[mask] / librosa.note_to_hz('C1'))) % 12
    return root


# --- CHORD TEMPLATES ---

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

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


def build_templates():
    """Build normalized chord templates. Returns (template_matrix, label_list)."""
    templates, labels = [], []
    for root in range(12):
        for name, intervals in CHORD_TYPES.items():
            t = np.zeros(12)
            for iv in intervals:
                t[(root + iv) % 12] = 1.0
            t /= np.linalg.norm(t)
            templates.append(t)
            labels.append(f"{NOTE_NAMES[root]}{name}")
    # add N (no chord)
    templates.append(np.zeros(12))
    labels.append("N")
    return np.array(templates), labels


# --- CHORD ESTIMATION ---

def match_chords(chroma, bass_root, templates, labels, bass_weight=0.3):
    """
    Frame-wise chord estimation via template matching.
    Bass root acts as a prior that boosts templates sharing that root.
    """
    n_frames = chroma.shape[1]
    n_templates = len(labels)
    scores = np.zeros((n_templates, n_frames))

    for i in range(n_frames):
        frame = chroma[:, i]
        norm = np.linalg.norm(frame)
        if norm < 1e-6:
            scores[:, i] = 0
            scores[-1, i] = 1  # N (no chord)
            continue
        frame_n = frame / norm
        # cosine similarity with all templates
        sim = templates @ frame_n
        # bass root prior
        if not np.isnan(bass_root[i]):
            root_pc = int(bass_root[i])
            for j, label in enumerate(labels):
                if label == "N":
                    continue
                template_root = NOTE_NAMES.index(label.replace('min7','').replace('maj7','').replace('min','').replace('maj','').replace('dim','').replace('aug','').replace('7',''))
                if template_root == root_pc:
                    sim[j] += bass_weight
        scores[:, i] = sim

    return np.argmax(scores, axis=0)


def viterbi_smooth(frame_labels, n_states, self_prob=0.95):
    """Simple Viterbi smoothing to reduce spurious transitions."""
    n_frames = len(frame_labels)
    # transition: high self-loop, uniform otherwise
    trans = np.full((n_states, n_states), (1 - self_prob) / (n_states - 1))
    np.fill_diagonal(trans, self_prob)
    log_trans = np.log(trans + 1e-12)

    # emission: treat frame_labels as soft evidence
    log_emit = np.full((n_states, n_frames), -5.0)
    for t in range(n_frames):
        log_emit[frame_labels[t], t] = 0.0

    # viterbi
    viterbi = np.zeros((n_states, n_frames))
    backptr = np.zeros((n_states, n_frames), dtype=int)
    viterbi[:, 0] = log_emit[:, 0]

    for t in range(1, n_frames):
        for s in range(n_states):
            candidates = viterbi[:, t-1] + log_trans[:, s]
            backptr[s, t] = np.argmax(candidates)
            viterbi[s, t] = candidates[backptr[s, t]] + log_emit[s, t]

    # backtrace
    path = np.zeros(n_frames, dtype=int)
    path[-1] = np.argmax(viterbi[:, -1])
    for t in range(n_frames - 2, -1, -1):
        path[t] = backptr[path[t+1], t+1]
    return path


def frames_to_segments(path, labels, hop=HOP, sr=SR):
    """Collapse consecutive identical frames into (start, end, label) segments."""
    segments = []
    current = path[0]
    start = 0
    for i in range(1, len(path)):
        if path[i] != current:
            t_start = librosa.frames_to_time(start, sr=sr, hop_length=hop)
            t_end = librosa.frames_to_time(i, sr=sr, hop_length=hop)
            segments.append((t_start, t_end, labels[current]))
            current = path[i]
            start = i
    t_start = librosa.frames_to_time(start, sr=sr, hop_length=hop)
    t_end = librosa.frames_to_time(len(path), sr=sr, hop_length=hop)
    segments.append((t_start, t_end, labels[current]))
    return segments


def merge_short_segments(segments, chroma, templates, labels, hop=HOP, sr=SR, min_duration=0.3):
    """
    Merge segments shorter than min_duration with their most similar neighbor.
    chroma: (12, n_frames) normalized chroma matrix
    templates: (n_templates, 12) normalized template matrix
    """
    if not segments:
        return segments

    # Build frame-to-segment mapping and segment chroma
    seg_start_frames = [int(np.round(s[0] * sr / hop)) for s in segments]
    seg_end_frames = [int(np.round(s[1] * sr / hop)) for s in segments]
    seg_chromas = []
    for i, (start, end, _) in enumerate(segments):
        start_frame = seg_start_frames[i]
        end_frame = seg_end_frames[i]
        if start_frame < end_frame and end_frame <= chroma.shape[1]:
            seg_chroma = chroma[:, start_frame:end_frame].mean(axis=1)
            seg_chroma /= (np.linalg.norm(seg_chroma) + 1e-6)
            seg_chromas.append(seg_chroma)
        else:
            seg_chromas.append(np.zeros(12))

    # Iteratively merge short segments
    merged = list(segments)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            duration = merged[i][1] - merged[i][0]
            if duration < min_duration:
                changed = True
                # Find neighbor with highest similarity
                best_neighbor = -1
                best_sim = -1

                if i > 0:
                    # Compare with left neighbor
                    sim_left = np.dot(seg_chromas[i], seg_chromas[i - 1])
                    if sim_left > best_sim:
                        best_sim = sim_left
                        best_neighbor = i - 1

                if i < len(merged) - 1:
                    # Compare with right neighbor
                    sim_right = np.dot(seg_chromas[i], seg_chromas[i + 1])
                    if sim_right > best_sim:
                        best_sim = sim_right
                        best_neighbor = i + 1

                if best_neighbor >= 0:
                    # Merge with best neighbor
                    if best_neighbor < i:
                        # Merge into left neighbor
                        start_l, end_l, chord_l = merged[best_neighbor]
                        start_i, end_i, chord_i = merged[i]
                        start_frame_l = seg_start_frames[best_neighbor]
                        end_frame_l = seg_end_frames[best_neighbor]
                        start_frame_i = seg_start_frames[i]
                        end_frame_i = seg_end_frames[i]

                        # Recompute merged chroma as weighted average
                        n_frames_l = max(1, end_frame_l - start_frame_l)
                        n_frames_i = max(1, end_frame_i - start_frame_i)
                        merged_chroma = (seg_chromas[best_neighbor] * n_frames_l +
                                       seg_chromas[i] * n_frames_i) / (n_frames_l + n_frames_i)
                        merged_chroma /= (np.linalg.norm(merged_chroma) + 1e-6)
                        seg_chromas[best_neighbor] = merged_chroma

                        merged[best_neighbor] = (start_l, end_i, chord_l)
                        seg_end_frames[best_neighbor] = end_frame_i
                        merged.pop(i)
                        seg_chromas.pop(i)
                        seg_start_frames.pop(i)
                        seg_end_frames.pop(i)
                    else:
                        # Merge into right neighbor
                        start_i, end_i, chord_i = merged[i]
                        start_r, end_r, chord_r = merged[best_neighbor]
                        start_frame_i = seg_start_frames[i]
                        end_frame_i = seg_end_frames[i]
                        start_frame_r = seg_start_frames[best_neighbor]
                        end_frame_r = seg_end_frames[best_neighbor]

                        # Recompute merged chroma as weighted average
                        n_frames_i = max(1, end_frame_i - start_frame_i)
                        n_frames_r = max(1, end_frame_r - start_frame_r)
                        merged_chroma = (seg_chromas[i] * n_frames_i +
                                       seg_chromas[best_neighbor] * n_frames_r) / (n_frames_i + n_frames_r)
                        merged_chroma /= (np.linalg.norm(merged_chroma) + 1e-6)
                        seg_chromas[best_neighbor] = merged_chroma

                        merged[best_neighbor] = (start_i, end_r, chord_r)
                        seg_start_frames[best_neighbor] = start_frame_i
                        merged.pop(i)
                        seg_chromas.pop(i)
                        seg_start_frames.pop(i)
                        seg_end_frames.pop(i)
                break

    return merged


def reject_strays(segments, confidence_threshold=0.85):
    """
    Remove isolated chords that differ from neighbors if confidence is low.
    Replace with neighbor chord if segment[i-1] == segment[i+1] but segment[i] differs.
    """
    if len(segments) < 3:
        return segments

    result = list(segments)
    i = 1
    while i < len(result) - 1:
        prev_chord = result[i - 1][2]
        curr_chord = result[i][2]
        next_chord = result[i + 1][2]

        # Extract confidence from chord label (format: "Cmaj" -> confidence in last part)
        # For now, confidence is embedded in segment tuple as 4th element if available
        curr_confidence = 1.0  # Default high confidence
        if len(result[i]) > 3:
            curr_confidence = result[i][3]

        # Check stray pattern: prev == next, curr != prev, and low confidence
        if (prev_chord == next_chord and
            curr_chord != prev_chord and
            curr_confidence < confidence_threshold):

            # Merge all three into one segment with prev_chord
            start_time = result[i - 1][0]
            end_time = result[i + 1][1]
            merged_segment = (start_time, end_time, prev_chord)
            if len(result[i - 1]) > 3:
                merged_segment = merged_segment + (result[i - 1][3],)

            result[i - 1] = merged_segment
            result.pop(i)
            result.pop(i)  # Remove both curr and next
            # Don't increment i, check the next segment
        else:
            i += 1

    return result


# --- MAIN ---

def compute_frame_confidence(frame_chord_idx, chroma_frame, templates, labels):
    """Compute confidence (cosine similarity) for a given frame-chord match."""
    if np.linalg.norm(chroma_frame) < 1e-6:
        return 0.0
    chroma_norm = chroma_frame / np.linalg.norm(chroma_frame)
    return float(np.dot(templates[frame_chord_idx], chroma_norm))


def segments_with_confidence(segments, smoothed, chroma, templates, labels, hop=HOP, sr=SR):
    """Add confidence score to each segment based on average frame confidence."""
    n_frames = chroma.shape[1]
    frame_confidence = np.zeros(n_frames)

    # Compute per-frame confidence
    for i in range(n_frames):
        frame_confidence[i] = compute_frame_confidence(smoothed[i], chroma[:, i], templates, labels)

    # Average confidence within each segment
    segs_with_conf = []
    for start, end, label in segments:
        start_frame = int(np.round(start * sr / hop))
        end_frame = int(np.round(end * sr / hop))
        start_frame = max(0, min(start_frame, n_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, n_frames))

        if start_frame < end_frame:
            avg_conf = frame_confidence[start_frame:end_frame].mean()
        else:
            avg_conf = 0.0

        segs_with_conf.append((start, end, label, float(avg_conf)))

    return segs_with_conf


def analyze(other_path, bass_path, self_prob=0.95, bass_weight=0.3, min_segment_duration=0.3):
    """
    Full pipeline: extract chroma from both stems, estimate chords.
    Returns list of (start_sec, end_sec, chord_label, confidence).
    """
    print("Extracting chroma from 'other' stem...")
    chroma_other = extract_chroma_other(other_path)

    print("Extracting chroma from 'bass' stem...")
    chroma_bass = extract_chroma_bass(bass_path)

    print("Estimating bass root...")
    bass_root = estimate_bass_root(bass_path)

    # align lengths
    min_len = min(chroma_other.shape[1], chroma_bass.shape[1], len(bass_root))
    chroma_other = chroma_other[:, :min_len]
    chroma_bass = chroma_bass[:, :min_len]
    bass_root = bass_root[:min_len]

    # combine chroma: weighted sum
    chroma = 0.7 * chroma_other + 0.3 * chroma_bass
    # Normalize combined chroma
    chroma_norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    chroma_norms[chroma_norms < 1e-6] = 1.0
    chroma = chroma / chroma_norms

    print("Building templates and matching...")
    templates, labels = build_templates()
    frame_chords = match_chords(chroma, bass_root, templates, labels, bass_weight)

    print("Viterbi smoothing...")
    smoothed = viterbi_smooth(frame_chords, len(labels), self_prob)

    segments = frames_to_segments(smoothed, labels)

    print(f"\nInitial: {len(segments)} chord segments")

    # Add confidence scores
    segments = segments_with_confidence(segments, smoothed, chroma, templates, labels)

    # Post-processing: merge short segments
    print("Merging short segments...")
    segments = merge_short_segments(segments, chroma, templates, labels, min_duration=min_segment_duration)
    print(f"After duration merge: {len(segments)} segments")

    # Post-processing: reject strays
    print("Rejecting stray chords...")
    segments = reject_strays(segments, confidence_threshold=0.85)
    print(f"After stray rejection: {len(segments)} segments")

    print(f"\nFinal: {len(segments)} chord segments.\n")
    for start, end, label, conf in segments:
        print(f"  {start:7.2f}s - {end:7.2f}s  {label:12s}  confidence: {conf:.2f}")

    return segments


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python harmonic_analysis.py <other_stem.wav> <bass_stem.wav>")
        sys.exit(1)
    analyze(sys.argv[1], sys.argv[2])
