"""Tests for message types and schemas."""

import pytest
from src.core.messages import (
    MessageType, create_message, create_audio_chunk, create_control_message,
    create_error_message, create_stt_partial, create_stt_final,
    create_llm_partial, create_llm_final, create_tts_chunk, create_status_message,
    BaseMessage, AudioChunkMessage, ControlMessage, ErrorMessage,
    STTPartialMessage, STTFinalMessage, LLMPartialMessage, LLMFinalMessage,
    TTSChunkMessage, StatusMessage
)


class TestMessageTypes:
    """Test cases for message type enums."""
    
    def test_message_type_enum(self):
        """Test MessageType enum values."""
        assert MessageType.AUDIO_CHUNK == "audio_chunk"
        assert MessageType.CONTROL == "control"
        assert MessageType.SETTINGS == "settings"
        assert MessageType.ERROR == "error"
        assert MessageType.STT_PARTIAL == "stt_partial"
        assert MessageType.STT_FINAL == "stt_final"
        assert MessageType.LLM_PARTIAL == "llm_partial"
        assert MessageType.LLM_FINAL == "llm_final"
        assert MessageType.TTS_CHUNK == "tts_chunk"
        assert MessageType.STATUS == "status"


class TestMessageCreation:
    """Test cases for message creation functions."""
    
    def test_create_message(self):
        """Test basic message creation."""
        message = create_message(MessageType.STATUS, {"status": "connected"})
        
        assert message.type == MessageType.STATUS
        assert message.data == {"status": "connected"}
    
    def test_create_audio_chunk(self):
        """Test audio chunk message creation."""
        audio_data = b'\x00\x01\x02\x03'
        message = create_audio_chunk(audio_data, sequence=1, is_last=False)
        
        assert message.type == MessageType.AUDIO_CHUNK
        assert message.data["sequence"] == 1
        assert message.data["is_last"] is False
        assert message.data["audio_data"] == "00010203"  # hex string
        assert message.data["sample_rate"] == 16000
        assert message.data["channels"] == 1
    
    def test_create_control_message(self):
        """Test control message creation."""
        message = create_control_message("start_recording", session_id="test123")
        
        assert message.type == MessageType.CONTROL
        assert message.data["control_type"] == "start_recording"
        assert message.data["session_id"] == "test123"
    
    def test_create_error_message(self):
        """Test error message creation."""
        message = create_error_message("Test error", {"code": 500})
        
        assert message.type == MessageType.ERROR
        assert message.data["error"] == "Test error"
        assert message.data["details"] == {"code": 500}
    
    def test_create_stt_messages(self):
        """Test STT message creation."""
        # Partial STT message
        partial_msg = create_stt_partial("Hello", confidence=0.95)
        assert partial_msg.type == MessageType.STT_PARTIAL
        assert partial_msg.data["transcript"] == "Hello"
        assert partial_msg.data["confidence"] == 0.95
        
        # Final STT message
        final_msg = create_stt_final("Hello world", confidence=0.98)
        assert final_msg.type == MessageType.STT_FINAL
        assert final_msg.data["transcript"] == "Hello world"
        assert final_msg.data["confidence"] == 0.98
    
    def test_create_llm_messages(self):
        """Test LLM message creation."""
        # Partial LLM message
        partial_msg = create_llm_partial("Hello", is_complete=False)
        assert partial_msg.type == MessageType.LLM_PARTIAL
        assert partial_msg.data["text"] == "Hello"
        assert partial_msg.data["is_complete"] is False
        
        # Final LLM message
        final_msg = create_llm_final("Hello, how can I help you?")
        assert final_msg.type == MessageType.LLM_FINAL
        assert final_msg.data["text"] == "Hello, how can I help you?"
    
    def test_create_tts_chunk(self):
        """Test TTS chunk message creation."""
        audio_data = b'\x04\x05\x06\x07'
        message = create_tts_chunk(audio_data, sequence=2, is_last=True)
        
        assert message.type == MessageType.TTS_CHUNK
        assert message.data["sequence"] == 2
        assert message.data["is_last"] is True
        assert message.data["audio_data"] == "04050607"  # hex string
        assert message.data["sample_rate"] == 22050
        assert message.data["channels"] == 1
    
    def test_create_status_message(self):
        """Test status message creation."""
        message = create_status_message("processing", {"progress": 50})
        
        assert message.type == MessageType.STATUS
        assert message.data["status"] == "processing"
        assert message.data["details"] == {"progress": 50}


class TestMessageClasses:
    """Test cases for message classes."""
    
    def test_base_message(self):
        """Test BaseMessage class."""
        message = BaseMessage(type=MessageType.STATUS, data={"status": "test"})
        
        assert message.type == MessageType.STATUS
        assert message.data == {"status": "test"}
    
    def test_audio_chunk_message(self):
        """Test AudioChunkMessage class."""
        message = AudioChunkMessage(data={"audio_data": "test", "sequence": 1})
        
        assert message.type == MessageType.AUDIO_CHUNK
        assert message.data["audio_data"] == "test"
        assert message.data["sequence"] == 1
    
    def test_control_message(self):
        """Test ControlMessage class."""
        message = ControlMessage(data={"control_type": "start_recording"})
        
        assert message.type == MessageType.CONTROL
        assert message.data["control_type"] == "start_recording"
    
    def test_error_message(self):
        """Test ErrorMessage class."""
        message = ErrorMessage(data={"error": "Test error"})
        
        assert message.type == MessageType.ERROR
        assert message.data["error"] == "Test error"
    
    def test_stt_messages(self):
        """Test STT message classes."""
        # Partial message
        partial_msg = STTPartialMessage(data={"transcript": "Hello", "confidence": 0.9})
        assert partial_msg.type == MessageType.STT_PARTIAL
        assert partial_msg.data["transcript"] == "Hello"
        
        # Final message
        final_msg = STTFinalMessage(data={"transcript": "Hello world", "confidence": 0.95})
        assert final_msg.type == MessageType.STT_FINAL
        assert final_msg.data["transcript"] == "Hello world"
    
    def test_llm_messages(self):
        """Test LLM message classes."""
        # Partial message
        partial_msg = LLMPartialMessage(data={"text": "Hello", "is_complete": False})
        assert partial_msg.type == MessageType.LLM_PARTIAL
        assert partial_msg.data["text"] == "Hello"
        
        # Final message
        final_msg = LLMFinalMessage(data={"text": "Hello, how can I help?"})
        assert final_msg.type == MessageType.LLM_FINAL
        assert final_msg.data["text"] == "Hello, how can I help?"
    
    def test_tts_chunk_message(self):
        """Test TTSChunkMessage class."""
        message = TTSChunkMessage(data={"audio_data": "test", "sequence": 1})
        
        assert message.type == MessageType.TTS_CHUNK
        assert message.data["audio_data"] == "test"
        assert message.data["sequence"] == 1
    
    def test_status_message(self):
        """Test StatusMessage class."""
        message = StatusMessage(data={"status": "connected"})
        
        assert message.type == MessageType.STATUS
        assert message.data["status"] == "connected"


class TestMessageSerialization:
    """Test cases for message serialization."""
    
    def test_message_json_serialization(self):
        """Test that messages can be serialized to JSON."""
        message = create_status_message("test", {"value": 123})
        
        # Should be able to convert to dict
        message_dict = message.dict()
        assert message_dict["type"] == MessageType.STATUS
        assert message_dict["data"]["status"] == "test"
        
        # Should be able to serialize to JSON
        json_str = message.json()
        assert isinstance(json_str, str)
        assert MessageType.STATUS in json_str
    
    def test_audio_chunk_hex_encoding(self):
        """Test audio chunk hex encoding."""
        # Test with various byte patterns
        test_cases = [
            b'\x00\x01\x02\x03',
            b'\xFF\xFE\xFD\xFC',
            b'\x12\x34\x56\x78',
            b''  # Empty bytes
        ]
        
        for audio_data in test_cases:
            message = create_audio_chunk(audio_data, sequence=1)
            hex_data = message.data["audio_data"]
            
            # Should be a hex string
            assert isinstance(hex_data, str)
            
            # Should be able to decode back to original bytes
            if audio_data:
                decoded = bytes.fromhex(hex_data)
                assert decoded == audio_data
            else:
                assert hex_data == ""

