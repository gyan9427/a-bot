"""Whisper.cpp STT engine adapter for JUNO voice chatbot."""

import asyncio
import time
import subprocess
import tempfile
import os
from typing import Optional, AsyncGenerator, Tuple
import numpy as np
from ..utils.logging import get_logger
from ..audio.codec import AudioCodec

logger = get_logger(__name__)


class WhisperCppEngine:
    """Whisper.cpp based Speech-to-Text engine."""
    
    def __init__(self, model_path: str, whisper_cpp_path: str = "whisper.cpp",
                 language: str = "en", n_threads: int = 4):
        """
        Initialize Whisper.cpp engine.
        
        Args:
            model_path: Path to the Whisper model file (.bin)
            whisper_cpp_path: Path to whisper.cpp directory or executable
            language: Language code (en, es, fr, etc.)
            n_threads: Number of threads to use
        """
        self.model_path = model_path
        self.whisper_cpp_path = whisper_cpp_path
        self.language = language
        self.n_threads = n_threads
        self.sample_rate = 16000
        
        # Check if whisper.cpp is available
        self.executable_path = self._find_whisper_executable()
        
        logger.info(f"Initializing Whisper.cpp: model={model_path}, "
                   f"executable={self.executable_path}, language={language}")
    
    def _find_whisper_executable(self) -> str:
        """Find the whisper.cpp executable."""
        possible_paths = [
            self.whisper_cpp_path,
            os.path.join(self.whisper_cpp_path, "main"),
            os.path.join(self.whisper_cpp_path, "whisper"),
            "whisper",
            "whisper.cpp"
        ]
        
        for path in possible_paths:
            try:
                result = subprocess.run([path, "--help"], 
                                      capture_output=True, 
                                      timeout=5)
                if result.returncode == 0:
                    logger.info(f"Found whisper.cpp executable: {path}")
                    return path
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                continue
        
        raise RuntimeError(f"Could not find whisper.cpp executable. "
                          f"Tried paths: {possible_paths}")
    
    async def initialize(self) -> None:
        """Initialize the Whisper.cpp engine."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Test the executable
        try:
            result = await asyncio.create_subprocess_exec(
                self.executable_path, "--help",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await result.communicate()
            
            if result.returncode != 0:
                raise RuntimeError(f"whisper.cpp test failed: {stderr.decode()}")
            
            logger.info("Whisper.cpp engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Whisper.cpp: {e}")
            raise
    
    def is_initialized(self) -> bool:
        """Check if the engine is initialized."""
        return self.executable_path is not None and os.path.exists(self.model_path)
    
    async def transcribe_audio(self, audio_data: bytes, 
                             enable_vad: bool = True) -> Tuple[str, float, dict]:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Raw audio bytes (16-bit PCM)
            enable_vad: Whether to use VAD for better results
            
        Returns:
            Tuple of (transcript, confidence, metadata)
        """
        if not self.is_initialized():
            raise RuntimeError("Engine not initialized")
        
        start_time = time.time()
        
        try:
            # Convert bytes to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            audio_float = AudioCodec.int16_to_float32(audio_array)
            
            # Normalize audio
            audio_float = AudioCodec.normalize_audio(audio_float)
            
            # Trim silence if VAD is enabled
            if enable_vad:
                audio_float = AudioCodec.trim_silence(audio_float, self.sample_rate)
            
            if len(audio_float) == 0:
                return "", 0.0, {"error": "No audio data after processing"}
            
            # Convert back to int16 for whisper.cpp
            audio_int16 = AudioCodec.float32_to_int16(audio_float)
            
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                wav_data = AudioCodec.create_wav_file(
                    audio_int16.tobytes(), 
                    self.sample_rate, 
                    channels=1
                )
                temp_file.write(wav_data)
                temp_file.flush()
                
                # Run whisper.cpp
                cmd = [
                    self.executable_path,
                    "-m", self.model_path,
                    "-f", temp_file.name,
                    "-l", self.language,
                    "-t", str(self.n_threads),
                    "--no-timestamps",
                    "--print-colors", "false"
                ]
                
                if enable_vad:
                    cmd.extend(["--vad", "true"])
                
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                
                stdout, stderr = await process.communicate()
                
                # Clean up temp file
                os.unlink(temp_file.name)
                
                if process.returncode != 0:
                    error_msg = stderr.decode() if stderr else "Unknown error"
                    logger.error(f"whisper.cpp failed: {error_msg}")
                    return "", 0.0, {"error": error_msg}
                
                # Parse output
                output = stdout.decode().strip()
                lines = output.split('\n')
                
                # Extract transcript (usually the last non-empty line)
                transcript = ""
                for line in reversed(lines):
                    line = line.strip()
                    if line and not line.startswith('[') and not line.startswith('whisper'):
                        transcript = line
                        break
                
                # Calculate confidence (whisper.cpp doesn't provide this directly)
                # We'll estimate based on output quality
                confidence = 85.0 if transcript else 0.0
                
                processing_time = time.time() - start_time
                
                metadata = {
                    "processing_time_ms": processing_time * 1000,
                    "language": self.language,
                    "duration": len(audio_float) / self.sample_rate,
                    "model_path": self.model_path,
                    "n_threads": self.n_threads,
                    "engine": "whisper.cpp"
                }
                
                logger.info(f"Transcription completed: '{transcript[:50]}...' "
                           f"(confidence: {confidence:.1f}%, "
                           f"time: {processing_time*1000:.1f}ms)")
                
                return transcript, confidence, metadata
                
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return "", 0.0, {"error": str(e)}
    
    async def transcribe_stream(self, audio_stream: AsyncGenerator[bytes, None],
                              chunk_duration: float = 1.0) -> AsyncGenerator[Tuple[str, bool], None]:
        """
        Transcribe audio stream with partial results.
        
        Args:
            audio_stream: Async generator of audio chunks
            chunk_duration: Duration of each chunk in seconds
            
        Yields:
            Tuple of (transcript, is_final)
        """
        if not self.is_initialized():
            raise RuntimeError("Engine not initialized")
        
        audio_buffer = b''
        chunk_size = int(self.sample_rate * chunk_duration * 2)  # 2 bytes per sample
        
        async for audio_chunk in audio_stream:
            audio_buffer += audio_chunk
            
            # Process when we have enough data
            if len(audio_buffer) >= chunk_size:
                try:
                    transcript, confidence, metadata = await self.transcribe_audio(
                        audio_buffer, enable_vad=False
                    )
                    
                    if transcript:
                        yield transcript, False  # Partial result
                    
                    # Keep some overlap for better continuity
                    overlap_size = chunk_size // 4
                    audio_buffer = audio_buffer[-overlap_size:]
                    
                except Exception as e:
                    logger.error(f"Stream transcription error: {e}")
                    continue
        
        # Process remaining audio
        if len(audio_buffer) > self.sample_rate * 0.5 * 2:  # At least 0.5 seconds
            try:
                transcript, confidence, metadata = await self.transcribe_audio(
                    audio_buffer, enable_vad=True
                )
                if transcript:
                    yield transcript, True  # Final result
            except Exception as e:
                logger.error(f"Final transcription error: {e}")
    
    def get_supported_languages(self) -> list:
        """Get list of supported languages."""
        return [
            "en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh",
            "ar", "hi", "th", "vi", "tr", "pl", "nl", "sv", "da", "no",
            "fi", "cs", "hu", "ro", "bg", "hr", "sk", "sl", "et", "lv",
            "lt", "mt", "ga", "cy", "eu", "ca", "gl", "is", "mk", "sq",
            "sr", "bs", "me", "uk", "be", "ka", "hy", "az", "kk", "ky",
            "uz", "tg", "mn", "ne", "si", "my", "km", "lo", "ka", "am",
            "ti", "om", "so", "sw", "zu", "xh", "af", "sq", "eu", "ca"
        ]
    
    def get_model_info(self) -> dict:
        """Get information about the current model."""
        return {
            "engine": "whisper.cpp",
            "model_path": self.model_path,
            "executable_path": self.executable_path,
            "language": self.language,
            "n_threads": self.n_threads,
            "sample_rate": self.sample_rate,
            "initialized": self.is_initialized()
        }
    
    async def cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Whisper.cpp engine cleaned up")

