"""Main FastAPI application for JUNO voice chatbot."""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.config import settings
from src.utils.logging import setup_logging, get_logger
from src.routers.ws import websocket_endpoint, ws_manager
from src.core.session import session_manager

# Setup logging
setup_logging(level="INFO" if not settings.debug else "DEBUG")
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting JUNO voice chatbot server...")
    
    try:
        # Initialize AI engines
        await ws_manager.initialize_engines()
        logger.info("AI engines initialized successfully")
        
        # Start session cleanup task
        await session_manager.start_cleanup_task()
        logger.info("Session cleanup task started")
        
        logger.info(f"JUNO server started successfully on {settings.host}:{settings.port}")
        
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down JUNO voice chatbot server...")
    
    try:
        # Stop session cleanup task
        await session_manager.stop_cleanup_task()
        
        # Cleanup engines
        if ws_manager.stt_engine:
            await ws_manager.stt_engine.cleanup()
        if ws_manager.tts_engine:
            await ws_manager.tts_engine.cleanup()
        if ws_manager.llm_client:
            await ws_manager.llm_client.cleanup()
        
        logger.info("Server shutdown completed")
        
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")


# Create FastAPI app
app = FastAPI(
    title="JUNO Voice Chatbot",
    description="Local voice chatbot with Mistral LLM, offline STT/TTS",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "JUNO Voice Chatbot API",
        "version": "1.0.0",
        "status": "running",
        "bot_name": settings.bot_name
    }


@app.get("/healthz")
async def health_check():
    """Health check endpoint."""
    try:
        # Check if engines are initialized
        engines_status = {
            "stt_engine": ws_manager.stt_engine is not None and ws_manager.stt_engine.is_initialized(),
            "tts_engine": ws_manager.tts_engine is not None and ws_manager.tts_engine.is_initialized(),
            "llm_client": ws_manager.llm_client is not None and ws_manager.llm_client.is_initialized(),
        }
        
        all_healthy = all(engines_status.values())
        
        return {
            "status": "healthy" if all_healthy else "unhealthy",
            "engines": engines_status,
            "active_sessions": len(ws_manager.active_connections),
            "bot_name": settings.bot_name
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "unhealthy",
                "error": str(e),
                "bot_name": settings.bot_name
            }
        )


@app.get("/api/models")
async def get_available_models():
    """Get available LLM models."""
    try:
        if ws_manager.llm_client:
            models = await ws_manager.llm_client.get_available_models()
            return {"models": models}
        else:
            raise HTTPException(status_code=503, detail="LLM client not initialized")
    except Exception as e:
        logger.error(f"Failed to get models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model-info")
async def get_model_info():
    """Get current model information."""
    try:
        if ws_manager.llm_client:
            model_info = ws_manager.llm_client.get_client_info()
            return model_info
        else:
            raise HTTPException(status_code=503, detail="LLM client not initialized")
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/engines")
async def get_engines_info():
    """Get information about all AI engines."""
    try:
        engines_info = {}
        
        if ws_manager.stt_engine:
            engines_info["stt"] = ws_manager.stt_engine.get_model_info()
        
        if ws_manager.tts_engine:
            engines_info["tts"] = ws_manager.tts_engine.get_model_info()
        
        if ws_manager.llm_client:
            engines_info["llm"] = ws_manager.llm_client.get_client_info()
        
        return engines_info
        
    except Exception as e:
        logger.error(f"Failed to get engines info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sessions")
async def get_active_sessions():
    """Get information about active sessions."""
    try:
        sessions_info = []
        for session_id, session in ws_manager.sessions.items():
            sessions_info.append({
                "session_id": session_id,
                "created_at": session.created_at,
                "last_activity": session.last_activity,
                "message_count": len(session.messages),
                "metrics": session.get_metrics_dict()
            })
        
        return {
            "active_sessions": len(sessions_info),
            "sessions": sessions_info
        }
        
    except Exception as e:
        logger.error(f"Failed to get sessions info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sessions/{session_id}/clear")
async def clear_session_history(session_id: str):
    """Clear history for a specific session."""
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session.clear_history()
        if ws_manager.llm_manager:
            ws_manager.llm_manager.clear_history()
        
        return {"message": "Session history cleared", "session_id": session_id}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to clear session history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws")
async def websocket_route(websocket: WebSocket):
    """WebSocket endpoint for real-time communication."""
    await websocket_endpoint(websocket)


# Serve static files (for production deployment)
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:
    # Static directory doesn't exist, that's okay
    pass


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info" if not settings.debug else "debug"
    )

