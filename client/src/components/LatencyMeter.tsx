import React from 'react';
import { Clock, Mic, Brain, Volume2 } from 'lucide-react';

interface LatencyMetrics {
  stt_latency_ms: number;
  llm_latency_ms: number;
  tts_latency_ms: number;
  total_latency_ms: number;
  audio_duration_ms: number;
  message_count: number;
  session_duration_s: number;
}

interface LatencyMeterProps {
  metrics: LatencyMetrics;
  isVisible?: boolean;
}

export const LatencyMeter: React.FC<LatencyMeterProps> = ({ 
  metrics, 
  isVisible = true 
}) => {
  if (!isVisible) return null;

  const formatTime = (ms: number) => {
    if (ms < 1000) {
      return `${ms.toFixed(0)}ms`;
    }
    return `${(ms / 1000).toFixed(1)}s`;
  };

  const formatDuration = (seconds: number) => {
    if (seconds < 60) {
      return `${seconds.toFixed(0)}s`;
    }
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}m ${remainingSeconds.toFixed(0)}s`;
  };

  return (
    <div className="latency-meter">
      <div className="latency-item">
        <Mic className="latency-icon" size={16} />
        <div className="latency-label">STT</div>
        <div className="latency-value">{formatTime(metrics.stt_latency_ms)}</div>
      </div>
      
      <div className="latency-item">
        <Brain className="latency-icon" size={16} />
        <div className="latency-label">LLM</div>
        <div className="latency-value">{formatTime(metrics.llm_latency_ms)}</div>
      </div>
      
      <div className="latency-item">
        <Volume2 className="latency-icon" size={16} />
        <div className="latency-label">TTS</div>
        <div className="latency-value">{formatTime(metrics.tts_latency_ms)}</div>
      </div>
      
      <div className="latency-item">
        <Clock className="latency-icon" size={16} />
        <div className="latency-label">Total</div>
        <div className="latency-value">{formatTime(metrics.total_latency_ms)}</div>
      </div>
      
      <div className="latency-item">
        <div className="latency-label">Messages</div>
        <div className="latency-value">{metrics.message_count}</div>
      </div>
      
      <div className="latency-item">
        <div className="latency-label">Session</div>
        <div className="latency-value">{formatDuration(metrics.session_duration_s)}</div>
      </div>
    </div>
  );
};

