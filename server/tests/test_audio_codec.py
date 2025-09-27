"""Tests for audio codec utilities."""

import pytest
import numpy as np
from src.audio.codec import AudioCodec


class TestAudioCodec:
    """Test cases for AudioCodec class."""
    
    def test_float32_to_int16_conversion(self):
        """Test float32 to int16 conversion."""
        # Test normal range
        audio_float = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        audio_int16 = AudioCodec.float32_to_int16(audio_float)
        
        expected = np.array([0, 16383, -16383, 32767, -32767], dtype=np.int16)
        np.testing.assert_array_equal(audio_int16, expected)
    
    def test_int16_to_float32_conversion(self):
        """Test int16 to float32 conversion."""
        audio_int16 = np.array([0, 16383, -16383, 32767, -32767], dtype=np.int16)
        audio_float = AudioCodec.int16_to_float32(audio_int16)
        
        expected = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        np.testing.assert_array_almost_equal(audio_float, expected, decimal=5)
    
    def test_clipping_behavior(self):
        """Test that values are properly clipped."""
        # Test values outside [-1, 1] range
        audio_float = np.array([1.5, -1.5, 2.0, -2.0], dtype=np.float32)
        audio_int16 = AudioCodec.float32_to_int16(audio_float)
        
        # Should be clipped to [-32767, 32767]
        expected = np.array([32767, -32767, 32767, -32767], dtype=np.int16)
        np.testing.assert_array_equal(audio_int16, expected)
    
    def test_bytes_conversion(self):
        """Test bytes to float32 and back conversion."""
        # Create test audio data
        original_float = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        audio_bytes = AudioCodec.float32_to_bytes(original_float)
        converted_float = AudioCodec.bytes_to_float32(audio_bytes)
        
        np.testing.assert_array_almost_equal(original_float, converted_float, decimal=5)
    
    def test_resample_audio(self):
        """Test audio resampling."""
        # Create test signal
        orig_sr = 8000
        target_sr = 16000
        duration = 1.0  # 1 second
        t = np.linspace(0, duration, int(orig_sr * duration))
        audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz sine wave
        
        resampled = AudioCodec.resample_audio(audio, orig_sr, target_sr)
        
        # Check that resampled audio has correct length
        expected_length = int(target_sr * duration)
        assert len(resampled) == expected_length
        
        # Check that resampling doesn't change the signal too much
        # (basic sanity check)
        assert np.max(np.abs(resampled)) <= 1.1  # Allow some tolerance
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        # Create quiet audio
        quiet_audio = np.array([0.1, -0.1, 0.05, -0.05], dtype=np.float32)
        normalized = AudioCodec.normalize_audio(quiet_audio, target_db=-20.0)
        
        # Check that normalized audio is louder
        assert np.max(np.abs(normalized)) > np.max(np.abs(quiet_audio))
        
        # Check that values are still in valid range
        assert np.all(np.abs(normalized) <= 1.0)
    
    def test_trim_silence(self):
        """Test silence trimming."""
        # Create audio with silence at beginning and end
        silence = np.zeros(100, dtype=np.float32)
        speech = np.array([0.5, -0.5, 0.3, -0.3], dtype=np.float32)
        audio = np.concatenate([silence, speech, silence])
        
        trimmed = AudioCodec.trim_silence(audio, sample_rate=16000)
        
        # Should contain the speech part (with some padding)
        assert len(trimmed) > len(speech)
        assert len(trimmed) < len(audio)
    
    def test_wav_header_creation(self):
        """Test WAV header creation."""
        sample_rate = 16000
        channels = 1
        bits_per_sample = 16
        data_size = 1000
        
        header = AudioCodec.create_wav_header(sample_rate, channels, bits_per_sample, data_size)
        
        # Check header length
        assert len(header) == 44
        
        # Check RIFF header
        assert header[0:4] == b'RIFF'
        assert header[8:12] == b'WAVE'
        
        # Check fmt chunk
        assert header[12:16] == b'fmt '
        
        # Check data chunk
        assert header[36:40] == b'data'
    
    def test_wav_file_creation(self):
        """Test complete WAV file creation."""
        # Create test audio data
        audio_data = b'\x00\x01' * 100  # Simple test data
        
        wav_file = AudioCodec.create_wav_file(audio_data, sample_rate=16000, channels=1)
        
        # Check that WAV file has header + data
        assert len(wav_file) == 44 + len(audio_data)
        
        # Check WAV header
        assert wav_file[0:4] == b'RIFF'
        assert wav_file[8:12] == b'WAVE'
    
    def test_audio_chunking(self):
        """Test audio chunking functionality."""
        # Create test audio
        audio = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
        chunk_size = 3
        overlap = 1
        
        chunks = AudioCodec.split_audio_into_chunks(audio, chunk_size, overlap)
        
        # Should have multiple chunks
        assert len(chunks) > 1
        
        # First chunk should have correct size
        assert len(chunks[0]) == chunk_size
        
        # Merge chunks back
        merged = AudioCodec.merge_audio_chunks(chunks, overlap)
        
        # Should have reasonable length
        assert len(merged) > 0
        assert len(merged) <= len(audio) + overlap * len(chunks)

