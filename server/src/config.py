"""Configuration management for JUNO voice chatbot."""

import os
from typing import Optional
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Application settings."""
    
    # Ollama Configuration
    ollama_host: str = "http://localhost:11434"
    model_name: str = "mistral:latest"
    
    # STT Configuration
    whisper_device: str = "cpu"
    whisper_model: str = "base"
    whisper_language: str = "en"
    
    # TTS Configuration
    piper_voice: str = "en_US-lessac-medium"
    piper_speaker: int = 0
    piper_model_path: str = "/home/gyan/Documents/a-bot/models"
    
    # VAD Configuration
    vad_aggressiveness: int = 2
    vad_frame_duration: int = 30
    
    # Audio Configuration
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 1024
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True
    
    # JUNO Bot Configuration
    bot_name: str = "JUNO"
    system_prompt: str = "You are JUNO, a helpful and friendly AI assistant. You speak naturally and conversationally, keeping responses concise but informative."
    max_context_length: int = 4000
    temperature: float = 0.7
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "protected_namespaces": ("settings_",)
    }


# Global settings instance
settings = Settings()

# Alias for backward compatibility
config = settings
