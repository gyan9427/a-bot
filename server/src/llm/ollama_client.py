"""Ollama LLM client for JUNO voice chatbot."""

import asyncio
import time
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
import httpx
from ..utils.logging import get_logger

logger = get_logger(__name__)


class OllamaClient:
    """Ollama LLM client with streaming support."""
    
    def __init__(self, base_url: str = "http://localhost:11434", 
                 model_name: str = "mistral", timeout: int = 30):
        """
        Initialize Ollama client.
        
        Args:
            base_url: Ollama server URL
            model_name: Model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.timeout = timeout
        self.client: Optional[httpx.AsyncClient] = None
        
        logger.info(f"Initializing Ollama client: {base_url}, model: {model_name}")
    
    async def initialize(self) -> None:
        """Initialize the HTTP client."""
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
        )
        
        # Test connection
        try:
            await self._test_connection()
            logger.info("Ollama client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {e}")
            raise
    
    async def _test_connection(self) -> None:
        """Test connection to Ollama server."""
        if not self.client:
            raise RuntimeError("Client not initialized")
        
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            
            # Check if model is available
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            
            if self.model_name not in model_names:
                logger.warning(f"Model '{self.model_name}' not found. Available models: {model_names}")
                # Try to pull the model
                await self._pull_model()
            
        except httpx.RequestError as e:
            raise ConnectionError(f"Cannot connect to Ollama server at {self.base_url}: {e}")
    
    async def _pull_model(self) -> None:
        """Pull the model if it's not available."""
        logger.info(f"Pulling model '{self.model_name}'...")
        
        try:
            response = await self.client.post(
                f"{self.base_url}/api/pull",
                json={"name": self.model_name},
                timeout=httpx.Timeout(300.0)  # 5 minutes for model pull
            )
            response.raise_for_status()
            
            # Stream the pull progress
            async for line in response.aiter_lines():
                if line.strip():
                    try:
                        data = json.loads(line)
                        if "status" in data:
                            logger.info(f"Pull status: {data['status']}")
                    except json.JSONDecodeError:
                        continue
            
            logger.info(f"Model '{self.model_name}' pulled successfully")
            
        except Exception as e:
            logger.error(f"Failed to pull model '{self.model_name}': {e}")
            raise
    
    def is_initialized(self) -> bool:
        """Check if the client is initialized."""
        return self.client is not None
    
    async def generate_response(self, messages: List[Dict[str, str]], 
                              temperature: float = 0.7,
                              max_tokens: Optional[int] = None,
                              stream: bool = True) -> AsyncGenerator[str, None]:
        """
        Generate a response from the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Yields:
            Response text chunks
        """
        if not self.is_initialized():
            raise RuntimeError("Client not initialized")
        
        start_time = time.time()
        
        try:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                }
            }
            
            if max_tokens:
                payload["options"]["num_predict"] = max_tokens
            
            logger.info(f"Generating response with {len(messages)} messages, "
                       f"temperature={temperature}, stream={stream}")
            
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=httpx.Timeout(60.0)
            )
            response.raise_for_status()
            
            if stream:
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            
                            if "message" in data and "content" in data["message"]:
                                content = data["message"]["content"]
                                if content:
                                    yield content
                            
                            # Check if response is done
                            if data.get("done", False):
                                break
                                
                        except json.JSONDecodeError:
                            continue
            else:
                # Non-streaming response
                data = response.json()
                if "message" in data and "content" in data["message"]:
                    yield data["message"]["content"]
            
            processing_time = time.time() - start_time
            logger.info(f"LLM response completed in {processing_time:.2f}s")
            
        except httpx.RequestError as e:
            logger.error(f"LLM request failed: {e}")
            yield f"Error: Failed to generate response ({e})"
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            yield f"Error: {e}"
    
    async def generate_complete_response(self, messages: List[Dict[str, str]], 
                                       temperature: float = 0.7,
                                       max_tokens: Optional[int] = None) -> str:
        """
        Generate a complete response (non-streaming).
        
        Args:
            messages: List of message dictionaries
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Complete response text
        """
        response_parts = []
        async for chunk in self.generate_response(messages, temperature, max_tokens, stream=False):
            response_parts.append(chunk)
        
        return "".join(response_parts)
    
    async def get_available_models(self) -> List[Dict[str, Any]]:
        """Get list of available models."""
        if not self.is_initialized():
            raise RuntimeError("Client not initialized")
        
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            
            data = response.json()
            return data.get("models", [])
            
        except Exception as e:
            logger.error(f"Failed to get available models: {e}")
            return []
    
    async def get_model_info(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get information about a specific model."""
        if not self.is_initialized():
            raise RuntimeError("Client not initialized")
        
        model = model_name or self.model_name
        
        try:
            response = await self.client.post(
                f"{self.base_url}/api/show",
                json={"name": model}
            )
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"Failed to get model info for '{model}': {e}")
            return {}
    
    def set_model(self, model_name: str) -> None:
        """Set the model to use."""
        self.model_name = model_name
        logger.info(f"Model set to: {model_name}")
    
    def get_client_info(self) -> Dict[str, Any]:
        """Get client information."""
        return {
            "base_url": self.base_url,
            "model_name": self.model_name,
            "timeout": self.timeout,
            "initialized": self.is_initialized()
        }
    
    async def cleanup(self) -> None:
        """Clean up the client."""
        if self.client:
            await self.client.aclose()
            self.client = None
        logger.info("Ollama client cleaned up")


class LLMManager:
    """Manager for LLM operations with conversation context."""
    
    def __init__(self, ollama_client: OllamaClient, system_prompt: str = ""):
        """
        Initialize LLM manager.
        
        Args:
            ollama_client: Ollama client instance
            system_prompt: System prompt for the assistant
        """
        self.client = ollama_client
        self.system_prompt = system_prompt
        self.conversation_history: List[Dict[str, str]] = []
        
        if system_prompt:
            self.conversation_history.append({
                "role": "system",
                "content": system_prompt
            })
    
    async def generate_response(self, user_message: str, 
                              temperature: float = 0.7,
                              max_tokens: Optional[int] = None,
                              stream: bool = True) -> AsyncGenerator[str, None]:
        """
        Generate a response to a user message.
        
        Args:
            user_message: User's message
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Yields:
            Response text chunks
        """
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        # Generate response
        response_parts = []
        async for chunk in self.client.generate_response(
            self.conversation_history, temperature, max_tokens, stream
        ):
            response_parts.append(chunk)
            yield chunk
        
        # Add assistant response to history
        if response_parts:
            assistant_response = "".join(response_parts)
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_response
            })
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
    
    def clear_history(self) -> None:
        """Clear conversation history (except system prompt)."""
        self.conversation_history = []
        if self.system_prompt:
            self.conversation_history.append({
                "role": "system",
                "content": self.system_prompt
            })
    
    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history."""
        return self.conversation_history.copy()
    
    def set_system_prompt(self, prompt: str) -> None:
        """Set the system prompt."""
        self.system_prompt = prompt
        
        # Update system message in history
        if self.conversation_history and self.conversation_history[0]["role"] == "system":
            self.conversation_history[0]["content"] = prompt
        else:
            self.conversation_history.insert(0, {
                "role": "system",
                "content": prompt
            })
    
    def get_context_length(self) -> int:
        """Get the total context length in characters."""
        return sum(len(msg["content"]) for msg in self.conversation_history)
    
    def trim_history(self, max_length: int) -> None:
        """Trim conversation history to fit within max_length."""
        if self.get_context_length() <= max_length:
            return
        
        # Keep system prompt and recent messages
        system_msg = None
        if self.conversation_history and self.conversation_history[0]["role"] == "system":
            system_msg = self.conversation_history.pop(0)
        
        # Remove oldest messages until we're within limits
        while self.get_context_length() > max_length and len(self.conversation_history) > 1:
            self.conversation_history.pop(0)
        
        # Re-add system message
        if system_msg:
            self.conversation_history.insert(0, system_msg)

