/**
 * WebSocket client for JUNO voice chatbot
 */

export interface WebSocketMessage {
  type: string;
  data: any;
}

export interface AudioChunkData {
  audio_data: string; // hex string
  sequence: number;
  is_last: boolean;
  sample_rate: number;
  channels: number;
}

export interface ControlData {
  control_type: 'start_recording' | 'stop_recording' | 'toggle_recording' | 'clear_history';
}

export interface SettingsData {
  temperature?: number;
  model_name?: string;
  voice?: string;
  vad_enabled?: boolean;
}

export interface STTData {
  transcript: string;
  confidence: number;
}

export interface LLMData {
  text: string;
  is_complete?: boolean;
}

export interface TTSData {
  audio_data: string; // hex string
  sequence: number;
  is_last: boolean;
  sample_rate: number;
  channels: number;
}

export interface StatusData {
  status: string;
  details?: any;
}

export interface ErrorData {
  error: string;
  details?: any;
}

export type MessageHandler = (data: any) => void;

export class WebSocketClient {
  private ws: WebSocket | null = null;
  private url: string;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 5;
  private reconnectDelay = 1000;
  private isConnecting = false;
  private messageHandlers = new Map<string, MessageHandler[]>();
  private audioContext: AudioContext | null = null;
  private audioQueue: AudioBuffer[] = [];
  private isPlaying = false;

  constructor(url: string = 'ws://localhost:8000/ws') {
    this.url = url;
  }

  async connect(): Promise<void> {
    if (this.isConnecting || (this.ws && this.ws.readyState === WebSocket.OPEN)) {
      return;
    }

    this.isConnecting = true;

    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(this.url);

        this.ws.onopen = () => {
          console.log('WebSocket connected');
          this.isConnecting = false;
          this.reconnectAttempts = 0;
          this.emit('connected');
          resolve();
        };

        this.ws.onmessage = (event) => {
          this.handleMessage(event);
        };

        this.ws.onclose = (event) => {
          console.log('WebSocket disconnected:', event.code, event.reason, 'wasClean:', event.wasClean);
          this.isConnecting = false;
          this.emit('disconnected', { code: event.code, reason: event.reason });
          
          // Always try to reconnect unless it was a clean close or we've exceeded max attempts
          if (!event.wasClean && this.reconnectAttempts < this.maxReconnectAttempts) {
            console.log('Scheduling reconnection...');
            this.scheduleReconnect();
          } else if (event.wasClean) {
            console.log('Clean disconnect, not reconnecting');
          } else {
            console.log('Max reconnection attempts reached');
          }
        };

        this.ws.onerror = (error) => {
          console.error('WebSocket error:', error);
          this.isConnecting = false;
          this.emit('error', error);
          reject(error);
        };

      } catch (error) {
        this.isConnecting = false;
        reject(error);
      }
    });
  }

  private scheduleReconnect(): void {
    this.reconnectAttempts++;
    const delay = this.reconnectDelay * Math.pow(2, this.reconnectAttempts - 1);
    
    console.log(`Reconnecting in ${delay}ms (attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
    
    setTimeout(() => {
      if (this.reconnectAttempts <= this.maxReconnectAttempts) {
        this.connect().catch(console.error);
      }
    }, delay);
  }

  private handleMessage(event: MessageEvent): void {
    try {
      console.log('Received message type:', typeof event.data, 'isArrayBuffer:', event.data instanceof ArrayBuffer, 'isBlob:', event.data instanceof Blob);
      
      if (typeof event.data === 'string') {
        // JSON message
        const message: WebSocketMessage = JSON.parse(event.data);
        console.log('JSON message:', message.type);
        this.emit(message.type, message.data);
      } else if (event.data instanceof ArrayBuffer) {
        // Binary audio data
        console.log('Binary audio data received:', event.data.byteLength, 'bytes');
        this.handleAudioData(event.data);
      } else if (event.data instanceof Blob) {
        // Convert Blob to ArrayBuffer
        console.log('Blob audio data received, converting to ArrayBuffer');
        event.data.arrayBuffer().then(buffer => {
          this.handleAudioData(buffer);
        }).catch(error => {
          console.error('Error converting Blob to ArrayBuffer:', error);
        });
      } else {
        console.log('Unknown message type:', typeof event.data, event.data);
      }
    } catch (error) {
      console.error('Error handling message:', error);
    }
  }

  private async handleAudioData(audioData: ArrayBuffer): Promise<void> {
    try {
      console.log('Received audio data:', audioData.byteLength, 'bytes');
      
      if (!this.audioContext) {
        console.log('Creating new audio context');
        this.audioContext = new (window.AudioContext || (window as any).webkitAudioContext)();
      }

      if (this.audioContext.state === 'suspended') {
        console.log('Resuming suspended audio context');
        await this.audioContext.resume();
      }

      console.log('Decoding audio data...');
      const audioBuffer = await this.audioContext.decodeAudioData(audioData);
      console.log('Audio decoded successfully:', audioBuffer.duration, 'seconds', 'sampleRate:', audioBuffer.sampleRate);
      
      this.audioQueue.push(audioBuffer);
      
      if (!this.isPlaying) {
        console.log('Starting audio playback');
        this.playNextAudio();
      } else {
        console.log('Audio already playing, queued for later');
      }
    } catch (error) {
      console.error('Error handling audio data:', error);
      // Try to play a simple beep as fallback
      this.playFallbackBeep();
    }
  }

  private playFallbackBeep(): void {
    try {
      if (!this.audioContext) return;
      
      const oscillator = this.audioContext.createOscillator();
      const gainNode = this.audioContext.createGain();
      
      oscillator.connect(gainNode);
      gainNode.connect(this.audioContext.destination);
      
      oscillator.frequency.setValueAtTime(800, this.audioContext.currentTime);
      gainNode.gain.setValueAtTime(0.3, this.audioContext.currentTime);
      gainNode.gain.exponentialRampToValueAtTime(0.01, this.audioContext.currentTime + 0.5);
      
      oscillator.start(this.audioContext.currentTime);
      oscillator.stop(this.audioContext.currentTime + 0.5);
      
      console.log('Played fallback beep');
    } catch (error) {
      console.error('Error playing fallback beep:', error);
    }
  }

  private async playNextAudio(): Promise<void> {
    if (this.audioQueue.length === 0 || !this.audioContext) {
      this.isPlaying = false;
      return;
    }

    this.isPlaying = true;
    const audioBuffer = this.audioQueue.shift()!;
    
    try {
      console.log('Playing audio buffer:', audioBuffer.duration, 'seconds');
      
      const source = this.audioContext.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.audioContext.destination);
      
      source.onended = () => {
        console.log('Audio playback ended');
        this.playNextAudio();
      };
      
      source.onerror = (error) => {
        console.error('Audio playback error:', error);
        this.isPlaying = false;
      };
      
      source.start();
      console.log('Audio playback started');
    } catch (error) {
      console.error('Error starting audio playback:', error);
      this.isPlaying = false;
    }
  }

  sendMessage(type: string, data: any): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      console.warn('WebSocket not connected');
      return;
    }

    const message: WebSocketMessage = { type, data };
    this.ws.send(JSON.stringify(message));
  }

  sendAudioChunk(audioData: ArrayBuffer, sequence: number, isLast: boolean = false): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      console.warn('WebSocket not connected');
      return;
    }

    // Convert ArrayBuffer to hex string
    const uint8Array = new Uint8Array(audioData);
    const hexString = Array.from(uint8Array)
      .map(byte => byte.toString(16).padStart(2, '0'))
      .join('');

    const message: WebSocketMessage = {
      type: 'audio_chunk',
      data: {
        audio_data: hexString,
        sequence,
        is_last: isLast,
        sample_rate: 16000,
        channels: 1
      }
    };

    this.ws.send(JSON.stringify(message));
  }

  startRecording(): void {
    this.sendMessage('control', { control_type: 'start_recording' });
  }

  stopRecording(): void {
    this.sendMessage('control', { control_type: 'stop_recording' });
  }

  toggleRecording(): void {
    this.sendMessage('control', { control_type: 'toggle_recording' });
  }

  clearHistory(): void {
    this.sendMessage('control', { control_type: 'clear_history' });
  }

  updateSettings(settings: SettingsData): void {
    this.sendMessage('settings', settings);
  }

  on(event: string, handler: MessageHandler): void {
    if (!this.messageHandlers.has(event)) {
      this.messageHandlers.set(event, []);
    }
    this.messageHandlers.get(event)!.push(handler);
  }

  off(event: string, handler: MessageHandler): void {
    const handlers = this.messageHandlers.get(event);
    if (handlers) {
      const index = handlers.indexOf(handler);
      if (index > -1) {
        handlers.splice(index, 1);
      }
    }
  }

  private emit(event: string, data?: any): void {
    const handlers = this.messageHandlers.get(event);
    if (handlers) {
      handlers.forEach(handler => {
        try {
          handler(data);
        } catch (error) {
          console.error('Error in message handler:', error);
        }
      });
    }
  }

  disconnect(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.reconnectAttempts = this.maxReconnectAttempts; // Prevent reconnection
  }

  get readyState(): number {
    return this.ws?.readyState ?? WebSocket.CLOSED;
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  // Test method to verify audio playback
  testAudioPlayback(): void {
    console.log('Testing audio playback...');
    this.playFallbackBeep();
  }
}

