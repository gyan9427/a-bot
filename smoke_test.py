#!/usr/bin/env python3
"""
Smoke test for JUNO voice chatbot.
This script performs basic functionality tests without requiring full setup.
"""

import sys
import os
import asyncio
import tempfile
import numpy as np

# Add server src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'server', 'src'))

from audio.codec import AudioCodec
from audio.vad import VADProcessor
from core.messages import create_message, MessageType
from core.session import ChatSession, SessionManager


def test_audio_codec():
    """Test audio codec functionality."""
    print("Testing audio codec...")
    
    # Test float32 to int16 conversion
    audio_float = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    audio_int16 = AudioCodec.float32_to_int16(audio_float)
    assert len(audio_int16) == len(audio_float)
    
    # Test int16 to float32 conversion
    audio_float_back = AudioCodec.int16_to_float32(audio_int16)
    np.testing.assert_array_almost_equal(audio_float, audio_float_back, decimal=5)
    
    # Test bytes conversion
    audio_bytes = AudioCodec.float32_to_bytes(audio_float)
    audio_float_from_bytes = AudioCodec.bytes_to_float32(audio_bytes)
    np.testing.assert_array_almost_equal(audio_float, audio_float_from_bytes, decimal=5)
    
    # Test WAV file creation
    wav_data = AudioCodec.create_wav_file(audio_bytes, sample_rate=16000, channels=1)
    assert len(wav_data) > len(audio_bytes)
    assert wav_data.startswith(b'RIFF')
    
    print("✓ Audio codec tests passed")


def test_vad():
    """Test VAD functionality."""
    print("Testing VAD...")
    
    # Test VAD initialization
    vad = VADProcessor(aggressiveness=2, sample_rate=16000, frame_duration=30)
    assert vad.sample_rate == 16000
    assert vad.frame_duration == 30
    assert vad.frame_size == 480
    
    # Test frame processing
    frame_size_bytes = vad.frame_size * 2
    silence_frame = b'\x00' * frame_size_bytes
    result = vad.is_speech(silence_frame)
    assert isinstance(result, bool)
    
    # Test audio stream processing
    audio_data = silence_frame * 3  # 3 frames
    results = vad.process_audio_stream(audio_data)
    assert len(results) == 3
    for is_speech, frame_data in results:
        assert isinstance(is_speech, bool)
        assert len(frame_data) == frame_size_bytes
    
    print("✓ VAD tests passed")


def test_messages():
    """Test message creation and serialization."""
    print("Testing messages...")
    
    # Test basic message creation
    message = create_message(MessageType.STATUS, {"status": "test"})
    assert message.type == MessageType.STATUS
    assert message.data["status"] == "test"
    
    # Test audio chunk message
    audio_data = b'\x00\x01\x02\x03'
    audio_msg = create_message(MessageType.AUDIO_CHUNK, {
        "audio_data": audio_data.hex(),
        "sequence": 1,
        "is_last": False
    })
    assert audio_msg.type == MessageType.AUDIO_CHUNK
    assert audio_msg.data["sequence"] == 1
    
    # Test JSON serialization
    json_str = message.json()
    assert isinstance(json_str, str)
    assert MessageType.STATUS in json_str
    
    print("✓ Message tests passed")


def test_session():
    """Test session management."""
    print("Testing session management...")
    
    # Test session creation
    session = ChatSession("test_session", max_context_length=1000)
    assert session.session_id == "test_session"
    assert session.max_context_length == 1000
    assert len(session.messages) == 0
    
    # Test adding messages
    session.add_message("user", "Hello")
    session.add_message("assistant", "Hi there!")
    assert len(session.messages) == 2
    
    # Test context generation
    context = session.get_conversation_context("You are a helpful assistant.")
    assert len(context) == 3  # system + 2 messages
    assert context[0]["role"] == "system"
    assert context[1]["role"] == "user"
    assert context[2]["role"] == "assistant"
    
    # Test metrics
    session.update_metrics(stt_latency_ms=100.0, llm_latency_ms=200.0)
    metrics = session.get_metrics_dict()
    assert metrics["stt_latency_ms"] == 100.0
    assert metrics["llm_latency_ms"] == 200.0
    
    # Test session manager
    manager = SessionManager()
    session2 = manager.create_session("test_session_2")
    assert session2.session_id == "test_session_2"
    
    retrieved = manager.get_session("test_session_2")
    assert retrieved is not None
    assert retrieved.session_id == "test_session_2"
    
    print("✓ Session tests passed")


async def test_async_functionality():
    """Test async functionality."""
    print("Testing async functionality...")
    
    # Test session manager cleanup
    manager = SessionManager()
    session = manager.create_session("async_test")
    
    # Start cleanup task
    await manager.start_cleanup_task()
    
    # Stop cleanup task
    await manager.stop_cleanup_task()
    
    print("✓ Async tests passed")


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from config import settings
        from utils.logging import setup_logging, get_logger
        from llm.ollama_client import OllamaClient, LLMManager
        from stt.faster_whisper_engine import FasterWhisperEngine
        from stt.whisper_cpp_engine import WhisperCppEngine
        from tts.piper_tts import PiperTTS, PiperTTSManager
        from routers.ws import WebSocketManager
        print("✓ All imports successful")
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    
    return True


def main():
    """Run all smoke tests."""
    print("JUNO Voice Chatbot - Smoke Tests")
    print("=" * 40)
    
    try:
        # Test imports first
        if not test_imports():
            return 1
        
        # Test core functionality
        test_audio_codec()
        test_vad()
        test_messages()
        test_session()
        
        # Test async functionality
        asyncio.run(test_async_functionality())
        
        print("\n" + "=" * 40)
        print("✓ All smoke tests passed!")
        print("JUNO is ready for development and testing.")
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

