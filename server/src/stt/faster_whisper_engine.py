"""Faster-Whisper STT engine for JUNO voice chatbot."""

import asyncio
import time
from typing import Optional, AsyncGenerator, Tuple
import numpy as np
from faster_whisper import WhisperModel
from ..utils.logging import get_logger
from ..audio.codec import AudioCodec

logger = get_logger(__name__)


class FasterWhisperEngine:
    """Faster-Whisper based Speech-to-Text engine."""
    
    def __init__(self, model_size: str = "base", device: str = "cpu", 
                 language: str = "en", compute_type: str = "int8"):
        """
        Initialize Faster-Whisper engine.
        
        Args:
            model_size: Model size (tiny, base, small, medium, large)
            device: Device to use (cpu, cuda, auto)
            language: Language code (en, es, fr, etc.)
            compute_type: Compute type (int8, int16, float16, float32)
        """
        self.model_size = model_size
        self.device = device
        self.language = language
        self.compute_type = compute_type
        self.model: Optional[WhisperModel] = None
        self.sample_rate = 16000
        
        logger.info(f"Initializing Faster-Whisper: model={model_size}, "
                   f"device={device}, language={language}")
    
    async def initialize(self) -> None:
        """Initialize the Whisper model asynchronously."""
        try:
            # Run model loading in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None, 
                lambda: WhisperModel(
                    self.model_size, 
                    device=self.device,
                    compute_type=self.compute_type
                )
            )
            logger.info("Faster-Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Faster-Whisper model: {e}")
            raise
    
    def is_initialized(self) -> bool:
        """Check if the model is initialized."""
        return self.model is not None
    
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
            raise RuntimeError("Model not initialized")
        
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
            
            # Run transcription in thread pool
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_float,
                    language=self.language,
                    vad_filter=enable_vad,
                    vad_parameters=dict(min_silence_duration_ms=500)
                )
            )
            
            # Convert generator to list to avoid multiple iterations
            segments_list = list(segments)
            logger.info(f"Transcription segments count: {len(segments_list)}")
            
            # Combine segments into full transcript
            transcript = " ".join(segment.text.strip() for segment in segments_list)
            transcript = transcript.strip()
            logger.info(f"Combined transcript: '{transcript}'")
            
            # Calculate average confidence
            confidences = [segment.avg_logprob for segment in segments_list if hasattr(segment, 'avg_logprob')]
            confidence = np.mean(confidences) if confidences else 0.0
            
            # Convert log probability to confidence percentage
            confidence_percent = min(100.0, max(0.0, (confidence + 1.0) * 50.0))
            
            processing_time = time.time() - start_time
            
            metadata = {
                "processing_time_ms": processing_time * 1000,
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments_count": len(segments_list),
                "model_size": self.model_size,
                "device": self.device
            }
            
            logger.info(f"Transcription completed: '{transcript[:50]}...' "
                       f"(confidence: {confidence_percent:.1f}%, "
                       f"time: {processing_time*1000:.1f}ms)")
            
            return transcript, confidence_percent, metadata
            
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
            raise RuntimeError("Model not initialized")
        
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
            "engine": "faster-whisper",
            "model_size": self.model_size,
            "device": self.device,
            "language": self.language,
            "compute_type": self.compute_type,
            "sample_rate": self.sample_rate,
            "initialized": self.is_initialized()
        }
    
    async def cleanup(self) -> None:
        """Clean up resources."""
        self.model = None
        logger.info("Faster-Whisper engine cleaned up")

