"""Message types and schemas for WebSocket communication."""

from typing import Any, Dict, Optional, Union
from pydantic import BaseModel
from enum import Enum


class MessageType(str, Enum):
    """WebSocket message types."""
    AUDIO_CHUNK = "audio_chunk"
    CONTROL = "control"
    SETTINGS = "settings"
    ERROR = "error"
    STT_PARTIAL = "stt_partial"
    STT_FINAL = "stt_final"
    LLM_PARTIAL = "llm_partial"
    LLM_FINAL = "llm_final"
    TTS_CHUNK = "tts_chunk"
    STATUS = "status"


class ControlType(str, Enum):
    """Control message types."""
    START_RECORDING = "start_recording"
    STOP_RECORDING = "stop_recording"
    TOGGLE_RECORDING = "toggle_recording"
    CLEAR_HISTORY = "clear_history"


class BaseMessage(BaseModel):
    """Base message structure."""
    type: MessageType
    data: Dict[str, Any]


class AudioChunkMessage(BaseMessage):
    """Audio chunk message."""
    type: MessageType = MessageType.AUDIO_CHUNK
    data: Dict[str, Any]  # Contains audio data and metadata


class ControlMessage(BaseMessage):
    """Control message."""
    type: MessageType = MessageType.CONTROL
    data: Dict[str, Any]  # Contains control type and parameters


class SettingsMessage(BaseMessage):
    """Settings update message."""
    type: MessageType = MessageType.SETTINGS
    data: Dict[str, Any]  # Contains updated settings


class ErrorMessage(BaseMessage):
    """Error message."""
    type: MessageType = MessageType.ERROR
    data: Dict[str, Any]  # Contains error details


class STTPartialMessage(BaseMessage):
    """Partial STT result message."""
    type: MessageType = MessageType.STT_PARTIAL
    data: Dict[str, Any]  # Contains partial transcript


class STTFinalMessage(BaseMessage):
    """Final STT result message."""
    type: MessageType = MessageType.STT_FINAL
    data: Dict[str, Any]  # Contains final transcript


class LLMPartialMessage(BaseMessage):
    """Partial LLM response message."""
    type: MessageType = MessageType.LLM_PARTIAL
    data: Dict[str, Any]  # Contains partial LLM response


class LLMFinalMessage(BaseMessage):
    """Final LLM response message."""
    type: MessageType = MessageType.LLM_FINAL
    data: Dict[str, Any]  # Contains final LLM response


class TTSChunkMessage(BaseMessage):
    """TTS audio chunk message."""
    type: MessageType = MessageType.TTS_CHUNK
    data: Dict[str, Any]  # Contains TTS audio data


class StatusMessage(BaseMessage):
    """Status update message."""
    type: MessageType = MessageType.STATUS
    data: Dict[str, Any]  # Contains status information


def create_message(msg_type: MessageType, data: Dict[str, Any]) -> BaseMessage:
    """Create a message of the specified type."""
    return BaseMessage(type=msg_type, data=data)


def create_audio_chunk(audio_data: bytes, sequence: int, is_last: bool = False) -> AudioChunkMessage:
    """Create an audio chunk message."""
    return AudioChunkMessage(
        data={
            "audio_data": audio_data.hex(),  # Convert to hex string for JSON
            "sequence": sequence,
            "is_last": is_last,
            "sample_rate": 16000,
            "channels": 1
        }
    )


def create_control_message(control_type: ControlType, **kwargs) -> ControlMessage:
    """Create a control message."""
    return ControlMessage(
        data={
            "control_type": control_type,
            **kwargs
        }
    )


def create_error_message(error: str, details: Optional[Dict[str, Any]] = None) -> ErrorMessage:
    """Create an error message."""
    return ErrorMessage(
        data={
            "error": error,
            "details": details or {}
        }
    )


def create_stt_partial(transcript: str, confidence: float = 0.0) -> STTPartialMessage:
    """Create a partial STT message."""
    return STTPartialMessage(
        data={
            "transcript": transcript,
            "confidence": confidence
        }
    )


def create_stt_final(transcript: str, confidence: float = 0.0) -> STTFinalMessage:
    """Create a final STT message."""
    return STTFinalMessage(
        data={
            "transcript": transcript,
            "confidence": confidence
        }
    )


def create_llm_partial(text: str, is_complete: bool = False) -> LLMPartialMessage:
    """Create a partial LLM message."""
    return LLMPartialMessage(
        data={
            "text": text,
            "is_complete": is_complete
        }
    )


def create_llm_final(text: str) -> LLMFinalMessage:
    """Create a final LLM message."""
    return LLMFinalMessage(
        data={
            "text": text
        }
    )


def create_tts_chunk(audio_data: bytes, sequence: int, is_last: bool = False) -> TTSChunkMessage:
    """Create a TTS chunk message."""
    return TTSChunkMessage(
        data={
            "audio_data": audio_data.hex(),
            "sequence": sequence,
            "is_last": is_last,
            "sample_rate": 22050,  # Piper default
            "channels": 1
        }
    )


def create_status_message(status: str, details: Optional[Dict[str, Any]] = None) -> StatusMessage:
    """Create a status message."""
    return StatusMessage(
        data={
            "status": status,
            "details": details or {}
        }
    )

