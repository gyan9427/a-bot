import React, { useState, useRef, useEffect } from 'react';
import { Mic, MicOff, Square } from 'lucide-react';
import { WebSocketClient } from '../lib/ws';

interface VoiceButtonProps {
  wsClient: WebSocketClient;
  isConnected: boolean;
  onRecordingChange: (isRecording: boolean) => void;
}

export const VoiceButton: React.FC<VoiceButtonProps> = ({
  wsClient,
  isConnected,
  onRecordingChange
}) => {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [hasPermission, setHasPermission] = useState<boolean | null>(null);
  
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const sequenceRef = useRef(0);

  useEffect(() => {
    checkMicrophonePermission();
    return () => {
      stopRecording();
    };
  }, []);

  const checkMicrophonePermission = async () => {
    try {
      console.log('Checking microphone permission...');
      
      // Check if getUserMedia is available
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        console.error('getUserMedia not supported');
        setHasPermission(false);
        return;
      }
      
      // First try with basic audio constraints
      let stream;
      try {
        console.log('Trying advanced audio constraints...');
        stream = await navigator.mediaDevices.getUserMedia({ 
          audio: { 
            sampleRate: 16000,
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true
          } 
        });
        console.log('Advanced audio constraints successful');
      } catch (constraintError) {
        console.warn('Advanced audio constraints failed, trying basic constraints:', constraintError);
        // Fallback to basic audio constraints
        stream = await navigator.mediaDevices.getUserMedia({ 
          audio: true
        });
        console.log('Basic audio constraints successful');
      }
      
      if (stream) {
        console.log('Stream obtained, stopping tracks...');
        stream.getTracks().forEach(track => track.stop());
        setHasPermission(true);
        console.log('Microphone permission granted');
      }
    } catch (error) {
      console.error('Microphone permission denied:', error);
      setHasPermission(false);
    }
  };

  const startRecording = async () => {
    if (!isConnected || !hasPermission) return;

    try {
      setIsProcessing(true);

      // Get microphone stream with fallback
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            sampleRate: 16000,
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true
          }
        });
      } catch (constraintError) {
        console.warn('Advanced audio constraints failed, using basic constraints:', constraintError);
        stream = await navigator.mediaDevices.getUserMedia({
          audio: true
        });
      }

      mediaStreamRef.current = stream;

      // Create audio context
      const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({
        sampleRate: 16000
      });
      audioContextRef.current = audioContext;

      // Load audio worklet
      try {
        await audioContext.audioWorklet.addModule('/src/lib/audioWorklet/encoder-processor.js');
        
        // Create audio worklet node
        const workletNode = new AudioWorkletNode(audioContext, 'encoder-processor');
        workletNodeRef.current = workletNode;

        // Handle audio data from worklet
        workletNode.port.onmessage = (event) => {
          if (event.data.type === 'audioData') {
            wsClient.sendAudioChunk(event.data.data, event.data.sequence);
          }
        };

        // Connect audio nodes
        const source = audioContext.createMediaStreamSource(stream);
        source.connect(workletNode);
        
        console.log('Audio worklet loaded successfully');
      } catch (error) {
        console.error('Failed to load audio worklet:', error);
        // Fallback: use a simple script processor
        const scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
        scriptProcessor.onaudioprocess = (event) => {
          const inputBuffer = event.inputBuffer;
          const inputData = inputBuffer.getChannelData(0);
          
          // Convert float32 to int16
          const int16Buffer = new Int16Array(inputData.length);
          for (let i = 0; i < inputData.length; i++) {
            const sample = Math.max(-1, Math.min(1, inputData[i]));
            int16Buffer[i] = Math.round(sample * 32767);
          }
          
          wsClient.sendAudioChunk(int16Buffer.buffer, sequenceRef.current++);
        };
        
        const source = audioContext.createMediaStreamSource(stream);
        source.connect(scriptProcessor);
        scriptProcessor.connect(audioContext.destination);
        
        console.log('Using fallback script processor');
      }

      // Start recording
      wsClient.startRecording();
      setIsRecording(true);
      onRecordingChange(true);
      sequenceRef.current = 0;

    } catch (error) {
      console.error('Error starting recording:', error);
      setHasPermission(false);
    } finally {
      setIsProcessing(false);
    }
  };

  const stopRecording = () => {
    if (!isRecording) return;

    try {
      // Stop media stream
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach(track => track.stop());
        mediaStreamRef.current = null;
      }

      // Disconnect audio nodes
      if (workletNodeRef.current) {
        workletNodeRef.current.disconnect();
        workletNodeRef.current = null;
      }

      // Close audio context
      if (audioContextRef.current) {
        audioContextRef.current.close();
        audioContextRef.current = null;
      }

      // Stop recording
      wsClient.stopRecording();
      setIsRecording(false);
      onRecordingChange(false);

    } catch (error) {
      console.error('Error stopping recording:', error);
    }
  };

  const requestMicrophonePermission = async () => {
    try {
      await checkMicrophonePermission();
    } catch (error) {
      console.error('Failed to request microphone permission:', error);
    }
  };

  const toggleRecording = () => {
    if (isRecording) {
      stopRecording();
    } else if (!hasPermission) {
      requestMicrophonePermission();
    } else {
      startRecording();
    }
  };

  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.code === 'Space' && !isRecording && isConnected) {
      event.preventDefault();
      if (hasPermission) {
        startRecording();
      } else {
        requestMicrophonePermission();
      }
    }
  };

  const handleKeyUp = (event: KeyboardEvent) => {
    if (event.code === 'Space' && isRecording) {
      event.preventDefault();
      stopRecording();
    }
  };

  useEffect(() => {
    document.addEventListener('keydown', handleKeyDown);
    document.addEventListener('keyup', handleKeyUp);

    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('keyup', handleKeyUp);
    };
  }, [isRecording, isConnected, hasPermission]);

  const getButtonState = () => {
    if (!hasPermission) return 'no-permission';
    if (!isConnected) return 'disconnected';
    if (isProcessing) return 'processing';
    if (isRecording) return 'recording';
    return 'ready';
  };

  const buttonState = getButtonState();

  const getButtonContent = () => {
    switch (buttonState) {
      case 'no-permission':
        return (
          <>
            <MicOff className="voice-icon" />
            <span>Grant Mic Access</span>
          </>
        );
      case 'disconnected':
        return (
          <>
            <Mic className="voice-icon" />
            <span>Connect First</span>
          </>
        );
      case 'processing':
        return (
          <>
            <div className="loading" />
            <span>Starting...</span>
          </>
        );
      case 'recording':
        return (
          <>
            <Square className="voice-icon" />
            <span>Stop</span>
          </>
        );
      default:
        return (
          <>
            <Mic className="voice-icon" />
            <span>Hold Space</span>
          </>
        );
    }
  };

  return (
    <button
      className={`voice-button ${isRecording ? 'recording' : ''}`}
      onClick={toggleRecording}
      disabled={!hasPermission || !isConnected || isProcessing}
      title={
        hasPermission && isConnected
          ? isRecording
            ? 'Click to stop recording'
            : 'Click to start recording (or hold Space)'
          : hasPermission
          ? 'Connect to server first'
          : 'Microphone permission required'
      }
    >
      {getButtonContent()}
    </button>
  );
};

