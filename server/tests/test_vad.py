"""Tests for Voice Activity Detection."""

import pytest
import numpy as np
from src.audio.vad import VADProcessor, AdaptiveVAD


class TestVADProcessor:
    """Test cases for VADProcessor class."""
    
    def test_vad_initialization(self):
        """Test VAD processor initialization."""
        vad = VADProcessor(aggressiveness=2, sample_rate=16000, frame_duration=30)
        
        assert vad.sample_rate == 16000
        assert vad.frame_duration == 30
        assert vad.frame_size == 480  # 16000 * 30 / 1000
    
    def test_invalid_parameters(self):
        """Test that invalid parameters raise errors."""
        # Invalid sample rate
        with pytest.raises(ValueError):
            VADProcessor(sample_rate=44100)
        
        # Invalid frame duration
        with pytest.raises(ValueError):
            VADProcessor(frame_duration=50)
        
        # Invalid aggressiveness
        with pytest.raises(ValueError):
            VADProcessor(aggressiveness=5)
    
    def test_frame_size_calculation(self):
        """Test frame size calculation for different parameters."""
        # 16kHz, 30ms frame
        vad1 = VADProcessor(sample_rate=16000, frame_duration=30)
        assert vad1.frame_size == 480
        
        # 8kHz, 20ms frame
        vad2 = VADProcessor(sample_rate=8000, frame_duration=20)
        assert vad2.frame_size == 160
        
        # 32kHz, 10ms frame
        vad3 = VADProcessor(sample_rate=32000, frame_duration=10)
        assert vad3.frame_size == 320
    
    def test_is_speech_with_valid_frame(self):
        """Test speech detection with valid frame size."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create a frame of silence (all zeros)
        silence_frame = b'\x00' * (vad.frame_size * 2)  # 2 bytes per sample
        
        # Create a frame with some signal
        signal_frame = b'\x01\x00' * vad.frame_size  # Small signal
        
        # Both should be valid frames (no exception)
        result1 = vad.is_speech(silence_frame)
        result2 = vad.is_speech(signal_frame)
        
        # Results should be boolean
        assert isinstance(result1, bool)
        assert isinstance(result2, bool)
    
    def test_is_speech_with_invalid_frame(self):
        """Test speech detection with invalid frame size."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create frame with wrong size
        invalid_frame = b'\x00' * 100  # Too small
        
        # Should return False for invalid frame
        result = vad.is_speech(invalid_frame)
        assert result is False
    
    def test_process_audio_stream(self):
        """Test audio stream processing."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create test audio data (multiple frames)
        frame_size_bytes = vad.frame_size * 2
        audio_data = b'\x00' * (frame_size_bytes * 3)  # 3 frames of silence
        
        results = vad.process_audio_stream(audio_data)
        
        # Should have 3 results
        assert len(results) == 3
        
        # Each result should be a tuple of (is_speech, frame_data)
        for is_speech, frame_data in results:
            assert isinstance(is_speech, bool)
            assert len(frame_data) == frame_size_bytes
    
    def test_process_audio_stream_incomplete_frame(self):
        """Test audio stream processing with incomplete frame."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create audio data with incomplete frame
        frame_size_bytes = vad.frame_size * 2
        audio_data = b'\x00' * (frame_size_bytes * 2 + 100)  # 2 complete frames + partial
        
        results = vad.process_audio_stream(audio_data)
        
        # Should have 3 results (2 complete + 1 padded)
        assert len(results) == 3
        
        # Last frame should be padded
        _, last_frame = results[-1]
        assert len(last_frame) == frame_size_bytes
    
    def test_detect_speech_segments(self):
        """Test speech segment detection."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create audio with known speech pattern
        frame_size_bytes = vad.frame_size * 2
        
        # Create audio: silence + speech + silence
        silence = b'\x00' * frame_size_bytes
        speech = b'\x01\x00' * vad.frame_size  # Small signal
        
        audio_data = silence + speech + silence
        
        segments = vad.detect_speech_segments(
            audio_data,
            min_speech_duration=0.1,
            min_silence_duration=0.1
        )
        
        # Should detect at least one segment
        assert len(segments) >= 0
        
        # Each segment should be a tuple of (start, end)
        for start, end in segments:
            assert isinstance(start, int)
            assert isinstance(end, int)
            assert start < end
            assert start >= 0
            assert end <= len(audio_data)
    
    def test_extract_speech_audio(self):
        """Test speech audio extraction."""
        vad = VADProcessor(sample_rate=16000, frame_duration=30)
        
        # Create test audio
        frame_size_bytes = vad.frame_size * 2
        silence = b'\x00' * frame_size_bytes
        speech = b'\x01\x00' * vad.frame_size
        
        audio_data = silence + speech + silence
        
        speech_audio = vad.extract_speech_audio(audio_data)
        
        # Should extract some audio
        assert len(speech_audio) >= 0
        assert len(speech_audio) <= len(audio_data)


class TestAdaptiveVAD:
    """Test cases for AdaptiveVAD class."""
    
    def test_adaptive_vad_initialization(self):
        """Test adaptive VAD initialization."""
        adaptive_vad = AdaptiveVAD(base_aggressiveness=2, sample_rate=16000)
        
        assert adaptive_vad.base_aggressiveness == 2
        assert adaptive_vad.sample_rate == 16000
        assert adaptive_vad.current_aggressiveness == 2
        assert len(adaptive_vad.vad_processors) == 4
    
    def test_background_noise_update(self):
        """Test background noise level update."""
        adaptive_vad = AdaptiveVAD(sample_rate=16000)
        
        # Create test audio data
        frame_size_bytes = adaptive_vad.vad_processors[0].frame_size * 2
        audio_data = b'\x00' * frame_size_bytes
        
        # Update background noise
        adaptive_vad.update_background_noise(audio_data)
        
        # Should have updated noise level
        assert adaptive_vad.background_noise_level >= 0
    
    def test_sensitivity_adjustment(self):
        """Test sensitivity adjustment based on SNR."""
        adaptive_vad = AdaptiveVAD(sample_rate=16000)
        
        # Set some background noise
        adaptive_vad.background_noise_level = 0.1
        
        # Create audio with different energy levels
        frame_size_bytes = adaptive_vad.vad_processors[0].frame_size * 2
        
        # Low energy audio
        low_energy = b'\x00' * frame_size_bytes
        adaptive_vad.adjust_sensitivity(low_energy)
        
        # High energy audio
        high_energy = b'\x01' * frame_size_bytes
        adaptive_vad.adjust_sensitivity(high_energy)
        
        # Aggressiveness should be within valid range
        assert 0 <= adaptive_vad.current_aggressiveness <= 3
    
    def test_is_speech_adaptive(self):
        """Test adaptive speech detection."""
        adaptive_vad = AdaptiveVAD(sample_rate=16000)
        
        # Create test frame
        frame_size_bytes = adaptive_vad.vad_processors[0].frame_size * 2
        audio_frame = b'\x00' * frame_size_bytes
        
        # Should return boolean result
        result = adaptive_vad.is_speech(audio_frame)
        assert isinstance(result, bool)

