import { useState, useRef, useCallback } from 'react';

export function useAudioPlayback() {
  const [isPlaying, setIsPlaying] = useState(false);
  const audioCtxRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const mixBufferRef = useRef(null);
  const playStartTimeRef = useRef(0);
  const pauseOffsetRef = useRef(0);

  const setAudioContext = useCallback((ctx, mixBuffer) => {
    audioCtxRef.current = ctx;
    mixBufferRef.current = mixBuffer;
  }, []);

  const getCurrentTime = useCallback(() => {
    const ctx = audioCtxRef.current;
    if (!ctx) return 0;
    if (sourceNodeRef.current && isPlaying) {
      return ctx.currentTime - playStartTimeRef.current + pauseOffsetRef.current;
    }
    return pauseOffsetRef.current;
  }, [isPlaying]);

  const stopAudio = useCallback(() => {
    if (sourceNodeRef.current) {
      try { sourceNodeRef.current.stop(); } catch (e) { /* ignore */ }
      sourceNodeRef.current = null;
    }
    setIsPlaying(false);
  }, []);

  const playAudio = useCallback((offset) => {
    const ctx = audioCtxRef.current;
    const mix = mixBufferRef.current;
    if (!ctx || !mix) return;

    // Stop existing
    if (sourceNodeRef.current) {
      try { sourceNodeRef.current.stop(); } catch (e) { /* ignore */ }
      sourceNodeRef.current = null;
    }

    const source = ctx.createBufferSource();
    source.buffer = mix;
    source.connect(ctx.destination);
    source.start(0, offset);
    sourceNodeRef.current = source;
    playStartTimeRef.current = ctx.currentTime;
    pauseOffsetRef.current = offset;
    setIsPlaying(true);
  }, []);

  const togglePlayPause = useCallback(() => {
    if (isPlaying) {
      pauseOffsetRef.current = getCurrentTime();
      stopAudio();
    } else {
      playAudio(pauseOffsetRef.current);
    }
  }, [isPlaying, getCurrentTime, stopAudio, playAudio]);

  const reset = useCallback(() => {
    stopAudio();
    pauseOffsetRef.current = 0;
    playAudio(0);
  }, [stopAudio, playAudio]);

  const seekTo = useCallback((time) => {
    pauseOffsetRef.current = time;
    if (isPlaying) {
      playAudio(time);
    }
  }, [isPlaying, playAudio]);

  return {
    isPlaying,
    getCurrentTime,
    togglePlayPause,
    reset,
    seekTo,
    setAudioContext,
    stopAudio,
    pauseOffsetRef,
  };
}
