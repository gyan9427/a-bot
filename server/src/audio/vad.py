"""Voice Activity Detection (VAD) for JUNO voice chatbot."""

import numpy as np
import webrtcvad
from typing import List, Tuple, Optional
from ..utils.logging import get_logger

logger = get_logger(__name__)


class VADProcessor:
    """Voice Activity Detection processor using WebRTC VAD."""
    
    def __init__(self, aggressiveness: int = 2, sample_rate: int = 16000, 
                 frame_duration: int = 30):
        """
        Initialize VAD processor.
        
        Args:
            aggressiveness: VAD aggressiveness (0-3, higher = more aggressive)
            sample_rate: Audio sample rate (must be 8000, 16000, 32000, or 48000)
            frame_duration: Frame duration in ms (10, 20, or 30)
        """
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.frame_size = int(sample_rate * frame_duration / 1000)
        
        # Validate parameters
        if sample_rate not in [8000, 16000, 32000, 48000]:
            raise ValueError(f"Unsupported sample rate: {sample_rate}")
        if frame_duration not in [10, 20, 30]:
            raise ValueError(f"Unsupported frame duration: {frame_duration}")
        if aggressiveness not in [0, 1, 2, 3]:
            raise ValueError(f"Invalid aggressiveness: {aggressiveness}")
        
        self.vad = webrtcvad.Vad(aggressiveness)
        logger.info(f"VAD initialized: sample_rate={sample_rate}, "
                   f"frame_duration={frame_duration}ms, aggressiveness={aggressiveness}")
    
    def is_speech(self, audio_frame: bytes) -> bool:
        """
        Check if audio frame contains speech.
        
        Args:
            audio_frame: Raw audio bytes (must be exactly frame_size samples)
            
        Returns:
            True if speech detected, False otherwise
        """
        if len(audio_frame) != self.frame_size * 2:  # 2 bytes per sample (int16)
            logger.warning(f"Invalid frame size: {len(audio_frame)} bytes, "
                          f"expected {self.frame_size * 2}")
            return False
        
        try:
            return self.vad.is_speech(audio_frame, self.sample_rate)
        except Exception as e:
            logger.error(f"VAD error: {e}")
            return False
    
    def process_audio_stream(self, audio_data: bytes) -> List[Tuple[bool, bytes]]:
        """
        Process audio stream and return frame-by-frame speech detection.
        
        Args:
            audio_data: Raw audio bytes
            
        Returns:
            List of (is_speech, frame_data) tuples
        """
        frame_size_bytes = self.frame_size * 2  # 2 bytes per sample
        results = []
        
        for i in range(0, len(audio_data), frame_size_bytes):
            frame = audio_data[i:i + frame_size_bytes]
            if len(frame) == frame_size_bytes:
                is_speech = self.is_speech(frame)
                results.append((is_speech, frame))
            else:
                # Incomplete frame, pad with zeros
                padded_frame = frame + b'\x00' * (frame_size_bytes - len(frame))
                is_speech = self.is_speech(padded_frame)
                results.append((is_speech, padded_frame))
        
        return results
    
    def detect_speech_segments(self, audio_data: bytes, 
                              min_speech_duration: float = 0.1,
                              min_silence_duration: float = 0.5) -> List[Tuple[int, int]]:
        """
        Detect continuous speech segments in audio.
        
        Args:
            audio_data: Raw audio bytes
            min_speech_duration: Minimum duration for a speech segment (seconds)
            min_silence_duration: Minimum silence duration to end a segment (seconds)
            
        Returns:
            List of (start_byte, end_byte) tuples for speech segments
        """
        frames = self.process_audio_stream(audio_data)
        frame_size_bytes = self.frame_size * 2
        
        min_speech_frames = int(min_speech_duration * 1000 / self.frame_duration)
        min_silence_frames = int(min_silence_duration * 1000 / self.frame_duration)
        
        segments = []
        in_speech = False
        speech_start = 0
        silence_count = 0
        
        for i, (is_speech, frame_data) in enumerate(frames):
            if is_speech:
                if not in_speech:
                    # Start of speech
                    in_speech = True
                    speech_start = i * frame_size_bytes
                    silence_count = 0
                else:
                    # Continue speech
                    silence_count = 0
            else:
                if in_speech:
                    silence_count += 1
                    if silence_count >= min_silence_frames:
                        # End of speech segment
                        speech_end = (i - silence_count) * frame_size_bytes
                        speech_duration_frames = (speech_end - speech_start) // frame_size_bytes
                        
                        if speech_duration_frames >= min_speech_frames:
                            segments.append((speech_start, speech_end))
                        
                        in_speech = False
                        silence_count = 0
        
        # Handle case where speech continues to end of audio
        if in_speech:
            speech_end = len(audio_data)
            speech_duration_frames = (speech_end - speech_start) // frame_size_bytes
            if speech_duration_frames >= min_speech_frames:
                segments.append((speech_start, speech_end))
        
        return segments
    
    def extract_speech_audio(self, audio_data: bytes, 
                           min_speech_duration: float = 0.1,
                           min_silence_duration: float = 0.5) -> bytes:
        """
        Extract only the speech portions from audio.
        
        Args:
            audio_data: Raw audio bytes
            min_speech_duration: Minimum duration for a speech segment (seconds)
            min_silence_duration: Minimum silence duration to end a segment (seconds)
            
        Returns:
            Concatenated speech audio bytes
        """
        segments = self.detect_speech_segments(audio_data, min_speech_duration, min_silence_duration)
        
        if not segments:
            return b''
        
        # Concatenate all speech segments
        speech_audio = b''
        for start, end in segments:
            speech_audio += audio_data[start:end]
        
        return speech_audio


class AdaptiveVAD:
    """Adaptive VAD that adjusts sensitivity based on audio characteristics."""
    
    def __init__(self, base_aggressiveness: int = 2, sample_rate: int = 16000):
        self.base_aggressiveness = base_aggressiveness
        self.sample_rate = sample_rate
        self.vad_processors = [
            VADProcessor(aggressiveness=i, sample_rate=sample_rate)
            for i in range(4)
        ]
        self.current_aggressiveness = base_aggressiveness
        self.background_noise_level = 0.0
        self.speech_energy_history = []
        self.noise_energy_history = []
        
    def update_background_noise(self, audio_data: bytes) -> None:
        """Update background noise level estimation."""
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        energy = np.mean(audio_array.astype(np.float32) ** 2)
        
        # Use least aggressive VAD to detect non-speech
        is_speech = self.vad_processors[0].is_speech(audio_data[:len(audio_data)//self.vad_processors[0].frame_size*self.vad_processors[0].frame_size*2])
        
        if not is_speech:
            self.noise_energy_history.append(energy)
            if len(self.noise_energy_history) > 100:  # Keep last 100 samples
                self.noise_energy_history.pop(0)
            
            if self.noise_energy_history:
                self.background_noise_level = np.mean(self.noise_energy_history)
    
    def adjust_sensitivity(self, audio_data: bytes) -> None:
        """Adjust VAD sensitivity based on current audio conditions."""
        if self.background_noise_level == 0:
            return
        
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        current_energy = np.mean(audio_array.astype(np.float32) ** 2)
        
        # Calculate signal-to-noise ratio
        snr = 10 * np.log10(current_energy / self.background_noise_level) if self.background_noise_level > 0 else 0
        
        # Adjust aggressiveness based on SNR
        if snr > 20:  # High SNR, can be more aggressive
            self.current_aggressiveness = min(3, self.base_aggressiveness + 1)
        elif snr < 10:  # Low SNR, be less aggressive
            self.current_aggressiveness = max(0, self.base_aggressiveness - 1)
        else:
            self.current_aggressiveness = self.base_aggressiveness
    
    def is_speech(self, audio_frame: bytes) -> bool:
        """Check if audio frame contains speech using adaptive sensitivity."""
        self.update_background_noise(audio_frame)
        self.adjust_sensitivity(audio_frame)
        
        return self.vad_processors[self.current_aggressiveness].is_speech(audio_frame)

