"""Piper TTS engine for JUNO voice chatbot."""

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


class PiperTTS:
    """Piper Text-to-Speech engine."""
    
    def __init__(self, model_path: str, config_path: str, 
                 piper_executable: str = "piper", sample_rate: int = 22050):
        """
        Initialize Piper TTS engine.
        
        Args:
            model_path: Path to the Piper model file (.onnx)
            config_path: Path to the model config file (.json)
            piper_executable: Path to piper executable
            sample_rate: Output sample rate
        """
        self.model_path = model_path
        self.config_path = config_path
        self.piper_executable = piper_executable
        self.sample_rate = sample_rate
        self.channels = 1
        
        # Check if piper is available
        self.executable_path = self._find_piper_executable()
        
        logger.info(f"Initializing Piper TTS: model={model_path}, "
                   f"config={config_path}, executable={self.executable_path}")
    
    def _find_piper_executable(self) -> str:
        """Find the piper executable."""
        home_dir = os.path.expanduser("~")
        possible_paths = [
            self.piper_executable,
            "piper",
            f"{home_dir}/.local/bin/piper/piper",
            f"{home_dir}/.local/bin/piper",
            "/usr/local/bin/piper",
            "/usr/bin/piper",
            "./piper"
        ]
        
        for path in possible_paths:
            try:
                # Use absolute path for subprocess
                abs_path = os.path.abspath(path)
                result = subprocess.run([abs_path, "--help"], 
                                      capture_output=True, 
                                      timeout=5)
                if result.returncode == 0:
                    logger.info(f"Found piper executable: {abs_path}")
                    return abs_path
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                continue
        
        raise RuntimeError(f"Could not find piper executable. "
                          f"Tried paths: {possible_paths}")
    
    async def initialize(self) -> None:
        """Initialize the Piper TTS engine."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        # Test the executable
        try:
            result = await asyncio.create_subprocess_exec(
                self.executable_path, "--help",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await result.communicate()
            
            if result.returncode != 0:
                raise RuntimeError(f"piper test failed: {stderr.decode()}")
            
            logger.info("Piper TTS engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Piper TTS: {e}")
            raise
    
    def is_initialized(self) -> bool:
        """Check if the engine is initialized."""
        return (self.executable_path is not None and 
                os.path.exists(self.model_path) and 
                os.path.exists(self.config_path))
    
    async def synthesize(self, text: str, speaker_id: int = 0, 
                        speed: float = 1.0) -> Tuple[bytes, dict]:
        """
        Synthesize text to speech.
        
        Args:
            text: Text to synthesize
            speaker_id: Speaker ID (if model supports multiple speakers)
            speed: Speech speed multiplier
            
        Returns:
            Tuple of (audio_data, metadata)
        """
        if not self.is_initialized():
            raise RuntimeError("Engine not initialized")
        
        if not text.strip():
            return b'', {"error": "Empty text"}
        
        start_time = time.time()
        
        try:
            # Create temporary files
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as text_file:
                text_file.write(text)
                text_file.flush()
                
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
                    # Build piper command
                    cmd = [
                        self.executable_path,
                        "--model", self.model_path,
                        "--config", self.config_path,
                        "--output_file", audio_file.name,
                        "--speaker", str(speaker_id),
                        "--length_scale", str(1.0 / speed)  # piper uses length_scale (inverse of speed)
                    ]
                    
                    # Run piper with text input
                    process = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE
                    )
                    
                    stdout, stderr = await process.communicate(input=text.encode())
                    
                    if process.returncode != 0:
                        error_msg = stderr.decode() if stderr else "Unknown error"
                        logger.error(f"piper synthesis failed: {error_msg}")
                        return b'', {"error": error_msg}
                    
                    # Read generated audio
                    if os.path.exists(audio_file.name):
                        with open(audio_file.name, 'rb') as f:
                            audio_data = f.read()
                        
                        # Remove WAV header to get raw PCM data
                        if audio_data.startswith(b'RIFF'):
                            # Find data chunk
                            data_start = audio_data.find(b'data') + 8
                            if data_start > 7:
                                audio_data = audio_data[data_start:]
                        
                        os.unlink(audio_file.name)
                    else:
                        audio_data = b''
                    
                    # Clean up text file
                    os.unlink(text_file.name)
                    
                    processing_time = time.time() - start_time
                    audio_duration = len(audio_data) / (self.sample_rate * 2)  # 2 bytes per sample
                    
                    metadata = {
                        "processing_time_ms": processing_time * 1000,
                        "audio_duration_ms": audio_duration * 1000,
                        "text_length": len(text),
                        "speaker_id": speaker_id,
                        "speed": speed,
                        "sample_rate": self.sample_rate,
                        "channels": self.channels,
                        "engine": "piper"
                    }
                    
                    logger.info(f"TTS synthesis completed: '{text[:50]}...' "
                               f"(duration: {audio_duration:.2f}s, "
                               f"time: {processing_time*1000:.1f}ms)")
                    
                    return audio_data, metadata
                    
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            return b'', {"error": str(e)}
    
    async def synthesize_stream(self, text: str, speaker_id: int = 0, 
                              speed: float = 1.0, chunk_size: int = 4096) -> AsyncGenerator[bytes, None]:
        """
        Synthesize text to speech with streaming output.
        
        Args:
            text: Text to synthesize
            speaker_id: Speaker ID
            speed: Speech speed multiplier
            chunk_size: Size of audio chunks to yield
            
        Yields:
            Audio data chunks
        """
        if not self.is_initialized():
            raise RuntimeError("Engine not initialized")
        
        try:
            # First synthesize the complete audio
            audio_data, metadata = await self.synthesize(text, speaker_id, speed)
            
            if not audio_data:
                return
            
            # Stream the audio in chunks
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                yield chunk
                
                # Small delay to simulate streaming
                await asyncio.sleep(0.01)
                
        except Exception as e:
            logger.error(f"Streaming TTS synthesis failed: {e}")
    
    async def synthesize_sentence_stream(self, sentences: list, speaker_id: int = 0, 
                                       speed: float = 1.0) -> AsyncGenerator[Tuple[bytes, bool], None]:
        """
        Synthesize multiple sentences with streaming output.
        
        Args:
            sentences: List of sentences to synthesize
            speaker_id: Speaker ID
            speed: Speech speed multiplier
            
        Yields:
            Tuple of (audio_chunk, is_final_sentence)
        """
        if not self.is_initialized():
            raise RuntimeError("Engine not initialized")
        
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            try:
                audio_data, metadata = await self.synthesize(sentence, speaker_id, speed)
                
                if audio_data:
                    # Stream this sentence's audio
                    async for chunk in self.synthesize_stream(sentence, speaker_id, speed):
                        is_final = (i == len(sentences) - 1)
                        yield chunk, is_final
                
            except Exception as e:
                logger.error(f"Sentence synthesis failed: {e}")
                continue
    
    def get_supported_voices(self) -> list:
        """Get list of supported voices (if model supports multiple speakers)."""
        # This would need to be implemented based on the specific model
        # For now, return a default list
        return [{"id": 0, "name": "default", "language": "en"}]
    
    def get_model_info(self) -> dict:
        """Get information about the current model."""
        return {
            "engine": "piper",
            "model_path": self.model_path,
            "config_path": self.config_path,
            "executable_path": self.executable_path,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "initialized": self.is_initialized()
        }
    
    async def cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Piper TTS engine cleaned up")


class PiperTTSManager:
    """Manager for multiple Piper TTS voices."""
    
    def __init__(self):
        self.voices: dict = {}
        self.default_voice: Optional[str] = None
    
    async def add_voice(self, voice_id: str, model_path: str, config_path: str, 
                       piper_executable: str = "piper") -> None:
        """Add a new voice to the manager."""
        voice = PiperTTS(model_path, config_path, piper_executable)
        await voice.initialize()
        self.voices[voice_id] = voice
        
        if self.default_voice is None:
            self.default_voice = voice_id
        
        logger.info(f"Added voice: {voice_id}")
    
    def get_voice(self, voice_id: Optional[str] = None) -> Optional[PiperTTS]:
        """Get a voice by ID, or default voice if None."""
        if voice_id is None:
            voice_id = self.default_voice
        
        return self.voices.get(voice_id)
    
    def list_voices(self) -> list:
        """List all available voices."""
        return list(self.voices.keys())
    
    async def cleanup(self) -> None:
        """Clean up all voices."""
        for voice in self.voices.values():
            await voice.cleanup()
        self.voices.clear()
        logger.info("All Piper TTS voices cleaned up")
