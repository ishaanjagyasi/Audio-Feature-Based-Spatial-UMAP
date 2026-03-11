import { useState, useCallback, useEffect, useRef } from 'react';
import ControlPanel from './components/ControlPanel';
import Legend from './components/Legend';
import Timeline from './components/Timeline';
import CircleOfFifths from './components/CircleOfFifths';
import TonnetzPanel from './components/TonnetzPanel';
import Visualization from './components/Visualization';
import { useAudioPlayback } from './hooks/useAudioPlayback';
import { runPipeline } from './utils/audioProcessing';
import './App.css';

export default function App() {
  const [vizData, setVizData] = useState(null);
  const [status, setStatus] = useState('Upload an audio file to begin');
  const [progress, setProgress] = useState(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [stemVisible, setStemVisible] = useState({
    drums: true, bass: true, vocals: true, other: true,
  });

  const {
    isPlaying,
    getCurrentTime,
    togglePlayPause,
    reset,
    seekTo,
    setAudioContext,
    stopAudio,
  } = useAudioPlayback();

  const rafRef = useRef(null);

  // Update current time on each frame
  useEffect(() => {
    const tick = () => {
      if (vizData) {
        const ct = getCurrentTime();
        setCurrentTime(ct);
        if (ct > vizData.duration && isPlaying) {
          stopAudio();
        }
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [vizData, isPlaying, getCurrentTime, stopAudio]);

  const handleFileSelect = useCallback(async (file) => {
    try {
      setProgress(0);
      const onProgress = (msg, pct) => {
        setStatus(msg);
        setProgress(pct);
      };

      const result = await runPipeline(file, onProgress);
      setVizData(result.vizData);
      setAudioContext(result.audioCtx, result.stemAudioBuffers['_mix']);
      setStatus('Ready! Press PLAY');
      setProgress(null);
    } catch (err) {
      console.error(err);
      setStatus('Error: ' + err.message);
      setProgress(null);
    }
  }, [setAudioContext]);

  const handleStemToggle = useCallback((stem) => {
    setStemVisible(prev => ({ ...prev, [stem]: !prev[stem] }));
  }, []);

  return (
    <div className="app">
      <Visualization
        vizData={vizData}
        currentTime={currentTime}
        stemVisible={stemVisible}
      />

      <ControlPanel
        onFileSelect={handleFileSelect}
        isReady={!!vizData}
        isPlaying={isPlaying}
        onPlay={togglePlayPause}
        onReset={reset}
        status={status}
        progress={progress}
      />

      {vizData && (
        <Legend
          stemVisible={stemVisible}
          onToggle={handleStemToggle}
        />
      )}

      <Timeline
        vizData={vizData}
        currentTime={currentTime}
        onSeek={seekTo}
      />

      <CircleOfFifths
        vizData={vizData}
        currentTime={currentTime}
      />

      <TonnetzPanel
        vizData={vizData}
        currentTime={currentTime}
      />
    </div>
  );
}
