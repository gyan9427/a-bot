"""Session management for JUNO voice chatbot."""

import asyncio
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from .messages import MessageType, create_message


@dataclass
class ChatMessage:
    """A chat message in the conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionMetrics:
    """Session performance metrics."""
    stt_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    tts_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    audio_duration_ms: float = 0.0


class ChatSession:
    """Manages a chat session with conversation history and metrics."""
    
    def __init__(self, session_id: str, max_context_length: int = 4000):
        self.session_id = session_id
        self.max_context_length = max_context_length
        self.messages: List[ChatMessage] = []
        self.metrics = SessionMetrics()
        self.created_at = time.time()
        self.last_activity = time.time()
        
        # Current conversation state
        self.is_recording = False
        self.current_audio_buffer: List[bytes] = []
        self.current_stt_text = ""
        self.current_llm_text = ""
        
    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a message to the conversation history."""
        message = ChatMessage(
            role=role,
            content=content,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        self.messages.append(message)
        self.last_activity = time.time()
        
        # Trim messages if context is too long
        self._trim_context()
    
    def get_conversation_context(self, system_prompt: str) -> List[Dict[str, str]]:
        """Get the conversation context for LLM."""
        context = [{"role": "system", "content": system_prompt}]
        
        # Add recent messages
        for message in self.messages:
            context.append({
                "role": message.role,
                "content": message.content
            })
        
        return context
    
    def _trim_context(self) -> None:
        """Trim conversation history to fit within context length."""
        if not self.messages:
            return
            
        # Calculate total content length
        total_length = sum(len(msg.content) for msg in self.messages)
        
        # If within limits, keep all messages
        if total_length <= self.max_context_length:
            return
        
        # Remove oldest messages until we're within limits
        while total_length > self.max_context_length and len(self.messages) > 1:
            removed_msg = self.messages.pop(0)
            total_length -= len(removed_msg.content)
    
    def update_metrics(self, **kwargs) -> None:
        """Update session metrics."""
        for key, value in kwargs.items():
            if hasattr(self.metrics, key):
                setattr(self.metrics, key, value)
    
    def get_metrics_dict(self) -> Dict[str, Any]:
        """Get metrics as a dictionary."""
        return {
            "stt_latency_ms": self.metrics.stt_latency_ms,
            "llm_latency_ms": self.metrics.llm_latency_ms,
            "tts_latency_ms": self.metrics.tts_latency_ms,
            "total_latency_ms": self.metrics.total_latency_ms,
            "audio_duration_ms": self.metrics.audio_duration_ms,
            "message_count": len(self.messages),
            "session_duration_s": time.time() - self.created_at
        }
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.messages.clear()
        self.current_stt_text = ""
        self.current_llm_text = ""
    
    def start_recording(self) -> None:
        """Start recording audio."""
        self.is_recording = True
        self.current_audio_buffer.clear()
        self.current_stt_text = ""
        self.current_llm_text = ""
    
    def stop_recording(self) -> None:
        """Stop recording audio."""
        self.is_recording = False
    
    def add_audio_chunk(self, audio_data: bytes) -> None:
        """Add audio chunk to current recording."""
        if self.is_recording:
            self.current_audio_buffer.append(audio_data)
    
    def get_audio_buffer(self) -> bytes:
        """Get the complete audio buffer."""
        return b''.join(self.current_audio_buffer)
    
    def clear_audio_buffer(self) -> None:
        """Clear the current audio buffer."""
        self.current_audio_buffer.clear()


class SessionManager:
    """Manages multiple chat sessions."""
    
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
        self._cleanup_task: Optional[asyncio.Task] = None
    
    def create_session(self, session_id: str, max_context_length: int = 4000) -> ChatSession:
        """Create a new chat session."""
        session = ChatSession(session_id, max_context_length)
        self.sessions[session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Get an existing session."""
        return self.sessions.get(session_id)
    
    def remove_session(self, session_id: str) -> bool:
        """Remove a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False
    
    def cleanup_inactive_sessions(self, max_idle_time: int = 3600) -> int:
        """Remove sessions that have been inactive for too long."""
        current_time = time.time()
        inactive_sessions = []
        
        for session_id, session in self.sessions.items():
            if current_time - session.last_activity > max_idle_time:
                inactive_sessions.append(session_id)
        
        for session_id in inactive_sessions:
            del self.sessions[session_id]
        
        return len(inactive_sessions)
    
    async def start_cleanup_task(self, cleanup_interval: int = 300) -> None:
        """Start the background cleanup task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop(cleanup_interval))
    
    async def stop_cleanup_task(self) -> None:
        """Stop the background cleanup task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
    
    async def _cleanup_loop(self, cleanup_interval: int) -> None:
        """Background cleanup loop."""
        while True:
            try:
                await asyncio.sleep(cleanup_interval)
                removed_count = self.cleanup_inactive_sessions()
                if removed_count > 0:
                    print(f"Cleaned up {removed_count} inactive sessions")
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Error in cleanup loop: {e}")


# Global session manager
session_manager = SessionManager()

