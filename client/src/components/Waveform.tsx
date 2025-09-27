import React, { useState, useEffect, useRef } from 'react';

interface WaveformProps {
  isRecording: boolean;
  audioLevel?: number;
}

export const Waveform: React.FC<WaveformProps> = ({ isRecording, audioLevel = 0 }) => {
  const [bars, setBars] = useState<number[]>([]);
  const animationRef = useRef<number>();

  useEffect(() => {
    // Initialize bars
    const initialBars = Array.from({ length: 20 }, () => 0.2);
    setBars(initialBars);
  }, []);

  useEffect(() => {
    if (isRecording) {
      animateBars();
    } else {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
      // Reset bars to low level
      setBars(Array.from({ length: 20 }, () => 0.2));
    }

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isRecording]);

  const animateBars = () => {
    const updateBars = () => {
      setBars(prevBars => 
        prevBars.map(() => {
          // Generate random height with some variation
          const baseLevel = Math.max(0.1, audioLevel);
          const variation = (Math.random() - 0.5) * 0.3;
          return Math.max(0.1, Math.min(1, baseLevel + variation));
        })
      );
      
      if (isRecording) {
        animationRef.current = requestAnimationFrame(updateBars);
      }
    };
    
    updateBars();
  };

  return (
    <div className={`waveform ${isRecording ? 'recording' : ''}`}>
      <div className="waveform-bars">
        {bars.map((height, index) => (
          <div
            key={index}
            className="waveform-bar"
            style={{
              height: `${height * 100}%`,
              animationDelay: `${index * 0.05}s`
            }}
          />
        ))}
      </div>
    </div>
  );
};

