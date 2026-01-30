![Vocal Manifold Visualizer](Repo_img.png)

# Vocal Manifold Visualizer

This system transforms audio into an interactive 3D visualization by analyzing the spectral characteristics of sound over time. Rather than displaying a traditional waveform or spectrogram, it creates a spatial map where the geometry itself represents sonic similarity, allowing you to see the "shape" of a voice or musical performance.

## How the Audio is Analyzed

The audio file is divided into small overlapping frames (windows of 2048 samples with 512-sample hops), and each frame is analyzed to extract meaningful acoustic features:

- **MFCCs (Mel-Frequency Cepstral Coefficients)**: A set of 13 coefficients that capture the timbral characteristics of sound. MFCCs approximate how the human ear perceives frequency content, making them effective at distinguishing different vowel sounds, vocal textures, and tonal qualities. They are widely used in speech recognition and music information retrieval.

- **Chroma Features**: A 12-dimensional vector representing the energy distribution across the 12 pitch classes (C, C#, D, ... B). This captures the harmonic and melodic content of the sound, independent of octave. Chroma features help identify tonal centers and pitch patterns in the audio.

- **Spectral Centroid**: The "center of mass" of the frequency spectrum, indicating whether the sound energy is concentrated in lower or higher frequencies. A higher centroid means a brighter, sharper sound; a lower centroid indicates a darker, warmer tone.

- **RMS Energy**: The root mean square of the signal amplitude, representing the perceived loudness or intensity of each frame.

## Dimensionality Reduction with UMAP

Each audio frame produces a 25-dimensional feature vector (13 MFCCs + 12 chroma values). To visualize this in 3D space, we use UMAP (Uniform Manifold Approximation and Projection), a dimensionality reduction algorithm that compresses high-dimensional data while preserving local neighborhood relationships.

The key property of UMAP is that frames with similar acoustic content end up positioned close together in 3D space, while frames with different spectral characteristics are placed far apart. This means:

- Repeated syllables, sustained vowels, or consistent timbres will form tight clusters
- Transitions between different sounds create trajectories through the space
- Distinct phonemes, pitch shifts, or textural changes occupy separate regions of the manifold

## Visual Mapping

The extracted features are mapped to visual properties as follows:

| Visual Property | Mapped Feature | Description |
|-----------------|----------------|-------------|
| **Position (X, Y, Z)** | UMAP projection of MFCCs + Chroma | Represents timbral and harmonic similarity across the entire audio file |
| **Color** | Spectral Centroid | Purple/magenta for lower frequencies (darker sounds), cyan/green for higher frequencies (brighter sounds) |
| **Size** | RMS Energy | Louder moments produce larger spheres, quieter moments produce smaller ones |
| **Opacity** | RMS Energy | Quieter frames appear more transparent, louder moments are more solid |
| **Trajectory Line** | Temporal order | Connects all points chronologically, showing how sound evolves through feature space |

## Interactivity

- **Auto-rotation**: The visualization rotates slowly on its vertical axis, allowing observation from different angles
- **Manual orbit**: Click and drag to rotate the camera freely
- **Zoom**: Scroll to zoom in and out
- **Playback controls**: Use play/reset to watch the visualization build progressively as the audio plays

## Technical Stack

- **Three.js**: 3D rendering and scene management
- **Meyda**: Real-time audio feature extraction
- **UMAP-js**: Dimensionality reduction for manifold projection

## Usage

1. Open the HTML file in a browser (served via local server for best results)
2. Click "Choose file" and select an audio file
3. Wait for feature extraction and UMAP computation to complete
4. Press "Play" to watch the visualization build in sync with the audio
5. Use "Reset" to clear and replay
