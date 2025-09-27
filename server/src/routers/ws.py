"""WebSocket router for JUNO voice chatbot."""

import asyncio
import json
import time
import uuid
from typing import Dict, Any, Optional
from fastapi import WebSocket, WebSocketDisconnect
from ..core.messages import (
    MessageType, create_message, create_audio_chunk, create_control_message,
    create_error_message, create_stt_partial, create_stt_final,
    create_llm_partial, create_llm_final, create_tts_chunk, create_status_message
)
from ..core.session import session_manager, ChatSession
from ..stt.faster_whisper_engine import FasterWhisperEngine
from ..tts.piper_tts import PiperTTS
from ..llm.ollama_client import OllamaClient, LLMManager
from ..audio.vad import VADProcessor
from ..audio.codec import AudioCodec
from ..utils.logging import get_logger
from ..config import settings

logger = get_logger(__name__)


class WebSocketManager:
    """Manages WebSocket connections and message routing."""
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.sessions: Dict[str, ChatSession] = {}
        
        # Initialize engines
        self.stt_engine: Optional[FasterWhisperEngine] = None
        self.tts_engine: Optional[PiperTTS] = None
        self.llm_client: Optional[OllamaClient] = None
        self.llm_manager: Optional[LLMManager] = None
        self.vad_processor: Optional[VADProcessor] = None
        
        # Audio processing state
        self.audio_buffers: Dict[str, bytes] = {}
        self.recording_states: Dict[str, bool] = {}
    
    async def initialize_engines(self) -> None:
        """Initialize all AI engines."""
        try:
            # Initialize STT engine
            self.stt_engine = FasterWhisperEngine(
                model_size=settings.whisper_model,
                device=settings.whisper_device,
                language=settings.whisper_language
            )
            await self.stt_engine.initialize()
            
            # Initialize TTS engine
            self.tts_engine = PiperTTS(
                model_path=f"{settings.piper_model_path}/{settings.piper_voice}.onnx",
                config_path=f"{settings.piper_model_path}/{settings.piper_voice}.json"
            )
            await self.tts_engine.initialize()
            
            # Initialize LLM client
            self.llm_client = OllamaClient(
                base_url=settings.ollama_host,
                model_name=settings.model_name
            )
            await self.llm_client.initialize()
            
            # Initialize LLM manager
            self.llm_manager = LLMManager(
                self.llm_client,
                system_prompt=settings.system_prompt
            )
            
            # Initialize VAD
            self.vad_processor = VADProcessor(
                aggressiveness=settings.vad_aggressiveness,
                sample_rate=settings.sample_rate,
                frame_duration=settings.vad_frame_duration
            )
            
            logger.info("All AI engines initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize engines: {e}")
            raise
    
    async def connect(self, websocket: WebSocket, session_id: str) -> None:
        """Accept a WebSocket connection."""
        await websocket.accept()
        self.active_connections[session_id] = websocket
        
        # Create or get session
        session = session_manager.get_session(session_id)
        if not session:
            session = session_manager.create_session(
                session_id, 
                max_context_length=settings.max_context_length
            )
        self.sessions[session_id] = session
        
        # Initialize audio buffer
        self.audio_buffers[session_id] = b''
        self.recording_states[session_id] = False
        
        logger.info(f"WebSocket connected: {session_id}")
        
        # Send welcome message
        await self.send_message(session_id, create_status_message(
            "connected", 
            {"session_id": session_id, "bot_name": settings.bot_name}
        ))
    
    async def disconnect(self, session_id: str) -> None:
        """Handle WebSocket disconnection."""
        if session_id in self.active_connections:
            del self.active_connections[session_id]
        
        if session_id in self.sessions:
            del self.sessions[session_id]
        
        if session_id in self.audio_buffers:
            del self.audio_buffers[session_id]
        
        if session_id in self.recording_states:
            del self.recording_states[session_id]
        
        logger.info(f"WebSocket disconnected: {session_id}")
    
    async def send_message(self, session_id: str, message: Any) -> None:
        """Send a message to a specific session."""
        if session_id in self.active_connections:
            try:
                if hasattr(message, 'dict'):
                    # Pydantic model
                    await self.active_connections[session_id].send_text(message.json())
                elif isinstance(message, dict):
                    # Dictionary
                    await self.active_connections[session_id].send_text(json.dumps(message))
                else:
                    # String
                    await self.active_connections[session_id].send_text(str(message))
            except Exception as e:
                logger.error(f"Failed to send message to {session_id}: {e}")
    
    async def send_audio_chunk(self, session_id: str, audio_data: bytes) -> None:
        """Send binary audio data to a session."""
        if session_id in self.active_connections:
            try:
                logger.info(f"Sending audio chunk to {session_id}: {len(audio_data)} bytes")
                await self.active_connections[session_id].send_bytes(audio_data)
                logger.info(f"Audio chunk sent successfully to {session_id}")
            except Exception as e:
                logger.error(f"Failed to send audio to {session_id}: {e}")
                # Remove the connection if it's broken
                if session_id in self.active_connections:
                    del self.active_connections[session_id]
    
    async def handle_message(self, session_id: str, message: Dict[str, Any]) -> None:
        """Handle incoming WebSocket message."""
        try:
            msg_type = message.get("type")
            data = message.get("data", {})
            
            if msg_type == MessageType.AUDIO_CHUNK:
                await self._handle_audio_chunk(session_id, data)
            elif msg_type == MessageType.CONTROL:
                await self._handle_control_message(session_id, data)
            elif msg_type == MessageType.SETTINGS:
                await self._handle_settings_message(session_id, data)
            else:
                logger.warning(f"Unknown message type: {msg_type}")
                
        except Exception as e:
            logger.error(f"Error handling message for {session_id}: {e}")
            await self.send_message(session_id, create_error_message(
                "Message handling error", {"error": str(e)}
            ))
    
    async def _handle_audio_chunk(self, session_id: str, data: Dict[str, Any]) -> None:
        """Handle incoming audio chunk."""
        try:
            audio_data_hex = data.get("audio_data", "")
            sequence = data.get("sequence", 0)
            is_last = data.get("is_last", False)
            
            # Convert hex string back to bytes
            audio_data = bytes.fromhex(audio_data_hex)
            
            # Add to buffer
            self.audio_buffers[session_id] += audio_data
            
            # Process if this is the last chunk or buffer is large enough
            if is_last or len(self.audio_buffers[session_id]) > settings.sample_rate * 3 * 2:  # 3 seconds
                await self._process_audio_buffer(session_id)
                
        except Exception as e:
            logger.error(f"Error handling audio chunk for {session_id}: {e}")
    
    async def _handle_control_message(self, session_id: str, data: Dict[str, Any]) -> None:
        """Handle control message."""
        control_type = data.get("control_type")
        
        if control_type == "start_recording":
            self.recording_states[session_id] = True
            self.audio_buffers[session_id] = b''
            await self.send_message(session_id, create_status_message("recording_started"))
            
        elif control_type == "stop_recording":
            self.recording_states[session_id] = False
            await self._process_audio_buffer(session_id)
            await self.send_message(session_id, create_status_message("recording_stopped"))
            
        elif control_type == "toggle_recording":
            if self.recording_states.get(session_id, False):
                await self._handle_control_message(session_id, {"control_type": "stop_recording"})
            else:
                await self._handle_control_message(session_id, {"control_type": "start_recording"})
                
        elif control_type == "clear_history":
            session = self.sessions.get(session_id)
            if session:
                session.clear_history()
                if self.llm_manager:
                    self.llm_manager.clear_history()
            await self.send_message(session_id, create_status_message("history_cleared"))
    
    async def _handle_settings_message(self, session_id: str, data: Dict[str, Any]) -> None:
        """Handle settings update message."""
        # Update settings based on data
        if "temperature" in data and self.llm_manager:
            # Temperature will be applied per request
            pass
        
        if "model_name" in data and self.llm_client:
            self.llm_client.set_model(data["model_name"])
        
        await self.send_message(session_id, create_status_message("settings_updated"))
    
    async def _process_audio_buffer(self, session_id: str) -> None:
        """Process accumulated audio buffer."""
        if not self.audio_buffers.get(session_id):
            return
        
        audio_data = self.audio_buffers[session_id]
        self.audio_buffers[session_id] = b''
        
        if len(audio_data) < settings.sample_rate * 0.5 * 2:  # Less than 0.5 seconds
            return
        
        try:
            # STT Processing
            stt_start = time.time()
            transcript, confidence, metadata = await self.stt_engine.transcribe_audio(audio_data)
            stt_time = (time.time() - stt_start) * 1000
            
            if transcript:
                # Send partial STT result
                await self.send_message(session_id, create_stt_partial(transcript, confidence))
                
                # Send final STT result
                await self.send_message(session_id, create_stt_final(transcript, confidence))
                
                # Add to session
                session = self.sessions.get(session_id)
                if session:
                    session.add_message("user", transcript)
                    session.update_metrics(stt_latency_ms=stt_time)
                
                # LLM Processing
                await self._generate_llm_response(session_id, transcript)
            else:
                await self.send_message(session_id, create_error_message(
                    "No speech detected", {"confidence": confidence}
                ))
                
        except Exception as e:
            logger.error(f"Error processing audio for {session_id}: {e}")
            await self.send_message(session_id, create_error_message(
                "Audio processing error", {"error": str(e)}
            ))
    
    async def _generate_llm_response(self, session_id: str, user_text: str) -> None:
        """Generate LLM response and synthesize TTS."""
        if not self.llm_manager:
            return
        
        try:
            session = self.sessions.get(session_id)
            if not session:
                return
            
            # Generate LLM response
            llm_start = time.time()
            response_text = ""
            
            async for chunk in self.llm_manager.generate_response(
                user_text, 
                temperature=settings.temperature,
                stream=True
            ):
                response_text += chunk
                await self.send_message(session_id, create_llm_partial(chunk, False))
            
            llm_time = (time.time() - llm_start) * 1000
            
            # Send final LLM response
            await self.send_message(session_id, create_llm_final(response_text))
            
            # Add to session
            session.add_message("assistant", response_text)
            session.update_metrics(llm_latency_ms=llm_time)
            
            # TTS Processing
            await self._synthesize_tts(session_id, response_text)
            
        except Exception as e:
            logger.error(f"Error generating LLM response for {session_id}: {e}")
            await self.send_message(session_id, create_error_message(
                "LLM generation error", {"error": str(e)}
            ))
    
    async def _synthesize_tts(self, session_id: str, text: str) -> None:
        """Synthesize TTS audio and stream to client."""
        if not self.tts_engine or not text.strip():
            return
        
        try:
            session = self.sessions.get(session_id)
            if not session:
                return
            
            tts_start = time.time()
            sequence = 0
            
            # Synthesize and stream TTS
            async for audio_chunk in self.tts_engine.synthesize_stream(text):
                if audio_chunk:
                    # Create WAV chunk with header
                    wav_chunk = AudioCodec.create_wav_file(
                        audio_chunk, 
                        self.tts_engine.sample_rate, 
                        self.tts_engine.channels
                    )
                    
                    # Send as binary data
                    await self.send_audio_chunk(session_id, wav_chunk)
                    sequence += 1
                    
                    # Small delay to prevent overwhelming the connection
                    await asyncio.sleep(0.05)
            
            tts_time = (time.time() - tts_start) * 1000
            
            # Update session metrics
            if session:
                session.update_metrics(tts_latency_ms=tts_time)
                total_time = session.metrics.stt_latency_ms + session.metrics.llm_latency_ms + session.metrics.tts_latency_ms
                session.update_metrics(total_latency_ms=total_time)
                
                # Send metrics update
                await self.send_message(session_id, create_status_message(
                    "metrics_updated", 
                    session.get_metrics_dict()
                ))
            
        except Exception as e:
            logger.error(f"Error synthesizing TTS for {session_id}: {e}")
            await self.send_message(session_id, create_error_message(
                "TTS synthesis error", {"error": str(e)}
            ))


# Global WebSocket manager instance
ws_manager = WebSocketManager()


async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint handler."""
    session_id = str(uuid.uuid4())
    
    try:
        await ws_manager.connect(websocket, session_id)
        
        while True:
            # Receive message
            data = await websocket.receive()
            
            if data["type"] == "websocket.receive":
                if "text" in data:
                    # JSON message
                    message = json.loads(data["text"])
                    await ws_manager.handle_message(session_id, message)
                elif "bytes" in data:
                    # Binary audio data
                    audio_data = data["bytes"]
                    # Handle binary audio data if needed
                    pass
                    
    except WebSocketDisconnect:
        await ws_manager.disconnect(session_id)
    except Exception as e:
        logger.error(f"WebSocket error for {session_id}: {e}")
        await ws_manager.disconnect(session_id)
