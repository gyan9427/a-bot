import React, { useState, useEffect, useRef } from 'react';
import { Settings, RotateCcw, Wifi, WifiOff } from 'lucide-react';
import { WebSocketClient } from './lib/ws';
import { VoiceButton } from './components/VoiceButton';
import { Waveform } from './components/Waveform';
import { Transcript } from './components/Transcript';
import { BotStream } from './components/BotStream';
import { LatencyMeter } from './components/LatencyMeter';

interface AppSettings {
  temperature: number;
  modelName: string;
  voice: string;
  vadEnabled: boolean;
}

interface LatencyMetrics {
  stt_latency_ms: number;
  llm_latency_ms: number;
  tts_latency_ms: number;
  total_latency_ms: number;
  audio_duration_ms: number;
  message_count: number;
  session_duration_s: number;
}

const App: React.FC = () => {
  const [wsClient] = useState(() => new WebSocketClient());
  const [isConnected, setIsConnected] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showToast, setShowToast] = useState(false);
  const [toastMessage, setToastMessage] = useState('');
  const [toastType, setToastType] = useState<'success' | 'error' | 'warning'>('success');
  
  // Transcript states
  const [userTranscript, setUserTranscript] = useState('');
  const [userTranscriptPartial, setUserTranscriptPartial] = useState('');
  const [botResponse, setBotResponse] = useState('');
  const [botResponsePartial, setBotResponsePartial] = useState('');
  const [isBotGenerating, setIsBotGenerating] = useState(false);
  
  // Settings
  const [settings, setSettings] = useState<AppSettings>({
    temperature: 0.7,
    modelName: 'mistral',
    voice: 'en_US-lessac-medium',
    vadEnabled: true
  });
  
  // Metrics
  const [metrics, setMetrics] = useState<LatencyMetrics>({
    stt_latency_ms: 0,
    llm_latency_ms: 0,
    tts_latency_ms: 0,
    total_latency_ms: 0,
    audio_duration_ms: 0,
    message_count: 0,
    session_duration_s: 0
  });

  const toastTimeoutRef = useRef<NodeJS.Timeout>();

  useEffect(() => {
    // Register WebSocket event handlers
    wsClient.on('connected', () => {
      setIsConnected(true);
      setIsConnecting(false);
      showToastMessage('Connected to JUNO', 'success');
    });

    wsClient.on('disconnected', () => {
      setIsConnected(false);
      setIsConnecting(false);
      showToastMessage('Disconnected from server', 'warning');
    });

    wsClient.on('error', (error) => {
      setIsConnecting(false);
      showToastMessage(`Connection error: ${error}`, 'error');
    });

    // STT messages
    wsClient.on('stt_partial', (data) => {
      setUserTranscriptPartial(data.transcript || '');
    });

    wsClient.on('stt_final', (data) => {
      setUserTranscript(data.transcript || '');
      setUserTranscriptPartial('');
      setIsBotGenerating(true);
    });

    // LLM messages
    wsClient.on('llm_partial', (data) => {
      setBotResponsePartial(data.text || '');
      setIsBotGenerating(true);
    });

    wsClient.on('llm_final', (data) => {
      setBotResponse(data.text || '');
      setBotResponsePartial('');
      setIsBotGenerating(false);
    });

    // Status messages
    wsClient.on('status', (data) => {
      if (data.status === 'metrics_updated') {
        setMetrics(data.details || metrics);
      }
    });

    // Connect to WebSocket
    connect();

    return () => {
      wsClient.disconnect();
    };
  }, []);

  const connect = async () => {
    if (isConnecting || isConnected) return;
    
    setIsConnecting(true);
    try {
      await wsClient.connect();
    } catch (error) {
      console.error('Failed to connect:', error);
      setIsConnecting(false);
    }
  };

  const disconnect = () => {
    wsClient.disconnect();
  };

  const showToastMessage = (message: string, type: 'success' | 'error' | 'warning' = 'success') => {
    setToastMessage(message);
    setToastType(type);
    setShowToast(true);
    
    if (toastTimeoutRef.current) {
      clearTimeout(toastTimeoutRef.current);
    }
    
    toastTimeoutRef.current = setTimeout(() => {
      setShowToast(false);
    }, 3000);
  };

  const handleSettingsChange = (newSettings: Partial<AppSettings>) => {
    const updatedSettings = { ...settings, ...newSettings };
    setSettings(updatedSettings);
    wsClient.updateSettings(updatedSettings);
  };

  const clearHistory = () => {
    wsClient.clearHistory();
    setUserTranscript('');
    setUserTranscriptPartial('');
    setBotResponse('');
    setBotResponsePartial('');
    setIsBotGenerating(false);
    showToastMessage('History cleared', 'success');
  };

  const getConnectionStatus = () => {
    if (isConnecting) return 'connecting';
    if (isConnected) return 'connected';
    return 'disconnected';
  };

  const connectionStatus = getConnectionStatus();

  return (
    <div className="app">
      {/* Header */}
      <div className="app-header">
        <h1 className="app-title">JUNO</h1>
        <p className="app-subtitle">Your Local Voice AI Assistant</p>
      </div>

      {/* Connection Status */}
      <div className={`connection-status ${connectionStatus}`}>
        <div className="status-dot" />
        {connectionStatus === 'connected' && (
          <>
            <Wifi size={16} />
            <span>Connected to JUNO</span>
          </>
        )}
        {connectionStatus === 'connecting' && (
          <>
            <div className="loading" />
            <span>Connecting...</span>
          </>
        )}
        {connectionStatus === 'disconnected' && (
          <>
            <WifiOff size={16} />
            <span>Disconnected</span>
          </>
        )}
      </div>

      {/* Voice Button */}
      <VoiceButton
        wsClient={wsClient}
        isConnected={isConnected}
        onRecordingChange={setIsRecording}
      />

      {/* Waveform */}
      <Waveform isRecording={isRecording} />

      {/* Chat Area */}
      <div className="chat-area">
        {/* User Transcript */}
        <Transcript
          text={userTranscriptPartial || userTranscript}
          isPartial={!!userTranscriptPartial}
          title="You said"
        />

        {/* Bot Response */}
        <BotStream
          text={botResponsePartial || botResponse}
          isPartial={!!botResponsePartial}
          isGenerating={isBotGenerating}
        />
      </div>

      {/* Latency Meter */}
      <LatencyMeter metrics={metrics} />

      {/* Controls */}
      <div className="controls">
        <button
          className="control-button"
          onClick={() => setShowSettings(true)}
          disabled={!isConnected}
        >
          <Settings size={16} />
          Settings
        </button>
        
        <button
          className="control-button"
          onClick={clearHistory}
          disabled={!isConnected}
        >
          <RotateCcw size={16} />
          Clear History
        </button>
        
        <button
          className="control-button"
          onClick={() => wsClient.testAudioPlayback()}
          disabled={!isConnected}
        >
          🔊 Test Audio
        </button>
        
        {!isConnected && (
          <button
            className="control-button"
            onClick={connect}
            disabled={isConnecting}
          >
            {isConnecting ? <div className="loading" /> : <Wifi size={16} />}
            {isConnecting ? 'Connecting...' : 'Connect'}
          </button>
        )}
      </div>

      {/* Settings Modal */}
      {showSettings && (
        <div className="settings open">
          <div className="settings-content">
            <div className="settings-header">
              <h2 className="settings-title">Settings</h2>
              <button
                className="settings-close"
                onClick={() => setShowSettings(false)}
              >
                ×
              </button>
            </div>

            <div className="settings-group">
              <label className="settings-label">Temperature</label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={settings.temperature}
                onChange={(e) => handleSettingsChange({ temperature: parseFloat(e.target.value) })}
                className="settings-slider"
              />
              <div className="settings-value">{settings.temperature}</div>
            </div>

            <div className="settings-group">
              <label className="settings-label">Model</label>
              <select
                value={settings.modelName}
                onChange={(e) => handleSettingsChange({ modelName: e.target.value })}
                className="settings-select"
              >
                <option value="mistral">Mistral</option>
                <option value="llama2">Llama 2</option>
                <option value="codellama">Code Llama</option>
              </select>
            </div>

            <div className="settings-group">
              <label className="settings-label">Voice</label>
              <select
                value={settings.voice}
                onChange={(e) => handleSettingsChange({ voice: e.target.value })}
                className="settings-select"
              >
                <option value="en_US-lessac-medium">English (US) - Lessac</option>
                <option value="en_US-lessac-high">English (US) - Lessac High</option>
                <option value="en_GB-lessac-medium">English (GB) - Lessac</option>
              </select>
            </div>

            <div className="settings-group">
              <label className="settings-label">
                <input
                  type="checkbox"
                  checked={settings.vadEnabled}
                  onChange={(e) => handleSettingsChange({ vadEnabled: e.target.checked })}
                  style={{ marginRight: '8px' }}
                />
                Voice Activity Detection
              </label>
            </div>
          </div>
        </div>
      )}

      {/* Toast Notification */}
      {showToast && (
        <div className={`toast ${toastType} show`}>
          {toastMessage}
        </div>
      )}
    </div>
  );
};

export default App;

