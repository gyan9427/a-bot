"""Audio codec utilities for JUNO voice chatbot."""

import numpy as np
import soundfile as sf
from typing import Tuple, Optional
import io


class AudioCodec:
    """Audio encoding/decoding utilities."""
    
    @staticmethod
    def float32_to_int16(audio_float: np.ndarray) -> np.ndarray:
        """Convert float32 audio to int16."""
        # Clamp values to [-1, 1] range
        audio_float = np.clip(audio_float, -1.0, 1.0)
        # Convert to int16
        return (audio_float * 32767).astype(np.int16)
    
    @staticmethod
    def int16_to_float32(audio_int16: np.ndarray) -> np.ndarray:
        """Convert int16 audio to float32."""
        return audio_int16.astype(np.float32) / 32767.0
    
    @staticmethod
    def bytes_to_float32(audio_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
        """Convert raw bytes to float32 audio array."""
        # Assume bytes are int16 PCM
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        return AudioCodec.int16_to_float32(audio_int16)
    
    @staticmethod
    def float32_to_bytes(audio_float: np.ndarray) -> bytes:
        """Convert float32 audio array to bytes."""
        audio_int16 = AudioCodec.float32_to_int16(audio_float)
        return audio_int16.tobytes()
    
    @staticmethod
    def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Simple resampling using linear interpolation."""
        if orig_sr == target_sr:
            return audio
        
        # Calculate resampling ratio
        ratio = target_sr / orig_sr
        new_length = int(len(audio) * ratio)
        
        # Create new time indices
        old_indices = np.arange(len(audio))
        new_indices = np.linspace(0, len(audio) - 1, new_length)
        
        # Interpolate
        return np.interp(new_indices, old_indices, audio)
    
    @staticmethod
    def normalize_audio(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """Normalize audio to target dB level."""
        if len(audio) == 0:
            return audio
        
        # Calculate RMS
        rms = np.sqrt(np.mean(audio ** 2))
        if rms == 0:
            return audio
        
        # Calculate current dB
        current_db = 20 * np.log10(rms)
        
        # Calculate gain
        gain = 10 ** ((target_db - current_db) / 20)
        
        # Apply gain
        normalized = audio * gain
        
        # Clamp to prevent clipping
        return np.clip(normalized, -1.0, 1.0)
    
    @staticmethod
    def trim_silence(audio: np.ndarray, sample_rate: int, 
                    silence_threshold: float = 0.01, 
                    min_silence_duration: float = 0.1) -> np.ndarray:
        """Trim silence from the beginning and end of audio."""
        if len(audio) == 0:
            return audio
        
        # Find non-silent regions
        is_speech = np.abs(audio) > silence_threshold
        
        # Find first and last speech samples
        speech_indices = np.where(is_speech)[0]
        if len(speech_indices) == 0:
            return np.array([])
        
        first_speech = speech_indices[0]
        last_speech = speech_indices[-1]
        
        # Add some padding
        min_samples = int(min_silence_duration * sample_rate)
        start = max(0, first_speech - min_samples)
        end = min(len(audio), last_speech + min_samples)
        
        return audio[start:end]
    
    @staticmethod
    def create_wav_header(sample_rate: int, channels: int, bits_per_sample: int, 
                         data_size: int) -> bytes:
        """Create WAV file header."""
        # WAV header structure
        header = bytearray(44)
        
        # RIFF header
        header[0:4] = b'RIFF'
        header[4:8] = (data_size + 36).to_bytes(4, 'little')
        header[8:12] = b'WAVE'
        
        # fmt chunk
        header[12:16] = b'fmt '
        header[16:20] = (16).to_bytes(4, 'little')  # fmt chunk size
        header[20:22] = (1).to_bytes(2, 'little')   # PCM format
        header[22:24] = channels.to_bytes(2, 'little')
        header[24:28] = sample_rate.to_bytes(4, 'little')
        header[28:32] = (sample_rate * channels * bits_per_sample // 8).to_bytes(4, 'little')
        header[32:34] = (channels * bits_per_sample // 8).to_bytes(2, 'little')
        header[34:36] = bits_per_sample.to_bytes(2, 'little')
        
        # data chunk
        header[36:40] = b'data'
        header[40:44] = data_size.to_bytes(4, 'little')
        
        return bytes(header)
    
    @staticmethod
    def create_wav_file(audio_data: bytes, sample_rate: int, channels: int = 1) -> bytes:
        """Create a complete WAV file from audio data."""
        bits_per_sample = 16
        data_size = len(audio_data)
        header = AudioCodec.create_wav_header(sample_rate, channels, bits_per_sample, data_size)
        return header + audio_data
    
    @staticmethod
    def split_audio_into_chunks(audio: np.ndarray, chunk_size: int, 
                               overlap: int = 0) -> list:
        """Split audio into overlapping chunks."""
        chunks = []
        start = 0
        
        while start < len(audio):
            end = min(start + chunk_size, len(audio))
            chunk = audio[start:end]
            chunks.append(chunk)
            start = end - overlap
            
            if end >= len(audio):
                break
        
        return chunks
    
    @staticmethod
    def merge_audio_chunks(chunks: list, overlap: int = 0) -> np.ndarray:
        """Merge overlapping audio chunks."""
        if not chunks:
            return np.array([])
        
        if overlap == 0:
            return np.concatenate(chunks)
        
        # Calculate total length
        total_length = sum(len(chunk) for chunk in chunks)
        if len(chunks) > 1:
            total_length -= overlap * (len(chunks) - 1)
        
        # Create output array
        merged = np.zeros(total_length, dtype=chunks[0].dtype)
        
        # Merge chunks with overlap handling
        pos = 0
        for i, chunk in enumerate(chunks):
            if i == 0:
                # First chunk
                merged[pos:pos + len(chunk)] = chunk
                pos += len(chunk)
            else:
                # Subsequent chunks with overlap
                overlap_start = max(0, pos - overlap)
                overlap_end = pos
                
                if overlap_start < overlap_end:
                    # Average overlapping samples
                    overlap_samples = overlap_end - overlap_start
                    chunk_overlap = chunk[:overlap_samples]
                    merged_overlap = merged[overlap_start:overlap_end]
                    merged[overlap_start:overlap_end] = (merged_overlap + chunk_overlap) / 2
                
                # Add non-overlapping part
                merged[pos:pos + len(chunk) - overlap_samples] = chunk[overlap_samples:]
                pos += len(chunk) - overlap_samples
        
        return merged

