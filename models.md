# JUNO Voice Chatbot - Model Information

This document provides information about the AI models used by JUNO and how to configure them.

## Large Language Models (LLM)

JUNO uses Ollama to run local LLMs. The default model is Mistral, but you can use any model supported by Ollama.

### Supported Models

#### Mistral (Default)
- **Model**: `mistral:latest`
- **Size**: ~4.1GB
- **Performance**: Excellent for general conversation
- **Install**: `ollama pull mistral`

#### Llama 2
- **Model**: `llama2:latest`
- **Size**: ~3.8GB
- **Performance**: Good for general conversation
- **Install**: `ollama pull llama2`

#### Code Llama
- **Model**: `codellama:latest`
- **Size**: ~3.8GB
- **Performance**: Excellent for code-related tasks
- **Install**: `ollama pull codellama`

#### Other Models
You can use any model from the [Ollama library](https://ollama.ai/library):
- `phi` - Microsoft's Phi model (smaller, faster)
- `gemma` - Google's Gemma model
- `qwen` - Alibaba's Qwen model
- `mixtral` - Mixtral 8x7B (larger, more capable)

### Changing the Model

1. **Via Web Interface**: Go to Settings and select a different model
2. **Via Environment Variable**: Set `MODEL_NAME` in your `.env` file
3. **Via API**: Send a settings update message with the new model name

### Model Performance Tips

- **For faster responses**: Use smaller models like `phi` or `gemma:2b`
- **For better quality**: Use larger models like `mixtral` or `llama2:70b`
- **For code tasks**: Use `codellama` or `deepseek-coder`
- **For multilingual**: Use models trained on multiple languages

## Speech-to-Text (STT)

JUNO supports two STT engines:

### Faster-Whisper (Default)
- **Engine**: faster-whisper
- **Models**: tiny, base, small, medium, large
- **Default**: base
- **Language**: English (configurable)
- **Performance**: Good balance of speed and accuracy

#### Available Models
- `tiny` - Fastest, least accurate (~39MB)
- `base` - Good balance (~74MB)
- `small` - Better accuracy (~244MB)
- `medium` - High accuracy (~769MB)
- `large` - Best accuracy (~1550MB)

#### Configuration
```bash
# In .env file
WHISPER_MODEL=base
WHISPER_LANGUAGE=en
WHISPER_DEVICE=cpu  # or cuda if you have GPU
```

### Whisper.cpp (Alternative)
- **Engine**: whisper.cpp
- **Models**: Same as faster-whisper
- **Performance**: Optimized for CPU, good for resource-constrained systems

#### Setup
```bash
# Install whisper.cpp
git clone https://github.com/ggerganov/whisper.cpp.git
cd whisper.cpp
make

# Download model
./models/download-ggml-model.sh base.en
```

#### Configuration
```bash
# In .env file
WHISPER_ENGINE=whisper.cpp
WHISPER_MODEL_PATH=/path/to/whisper.cpp/models/ggml-base.en.bin
```

## Text-to-Speech (TTS)

JUNO uses Piper TTS for high-quality, natural-sounding speech synthesis.

### Default Voice
- **Voice**: `en_US-lessac-medium`
- **Language**: English (US)
- **Quality**: Medium (good balance of quality and speed)
- **Size**: ~50MB

### Available Voices

#### English Voices
- `en_US-lessac-medium` - Default, balanced quality
- `en_US-lessac-high` - Higher quality, slower
- `en_US-lessac-low` - Lower quality, faster
- `en_GB-lessac-medium` - British English
- `en_AU-lessac-medium` - Australian English

#### Other Languages
- `es_ES-sharvard-medium` - Spanish
- `fr_FR-siwis-medium` - French
- `de_DE-thorsten-medium` - German
- `it_IT-riccardo-medium` - Italian
- `pt_BR-faber-medium` - Portuguese (Brazil)

### Voice Configuration
```bash
# In .env file
PIPER_VOICE=en_US-lessac-medium
PIPER_SPEAKER=0  # Speaker ID for multi-speaker models
```

### Downloading Additional Voices
```bash
# Create voices directory
mkdir -p ~/.local/share/piper/voices

# Download voice (example: Spanish)
cd ~/.local/share/piper/voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx.json
```

## Performance Optimization

### For CPU-Only Systems
1. Use smaller models:
   - LLM: `phi` or `gemma:2b`
   - STT: `tiny` or `base`
   - TTS: `low` quality voices

2. Adjust settings:
   ```bash
   # In .env file
   WHISPER_DEVICE=cpu
   VAD_AGGRESSIVENESS=3  # More aggressive VAD
   CHUNK_SIZE=512  # Smaller audio chunks
   ```

### For GPU-Accelerated Systems
1. Use larger models for better quality
2. Enable GPU acceleration:
   ```bash
   # In .env file
   WHISPER_DEVICE=cuda
   ```

### Memory Optimization
1. Limit context length:
   ```bash
   MAX_CONTEXT_LENGTH=2000  # Reduce from default 4000
   ```

2. Use streaming for large responses
3. Clear history regularly

## Troubleshooting

### Common Issues

#### Model Not Found
```bash
# Pull the model
ollama pull mistral
```

#### Out of Memory
- Use smaller models
- Reduce `MAX_CONTEXT_LENGTH`
- Close other applications

#### Poor Audio Quality
- Check microphone permissions
- Adjust VAD settings
- Use higher quality STT models

#### Slow Response
- Use smaller models
- Enable GPU acceleration
- Reduce audio chunk size

### Performance Monitoring
JUNO provides latency metrics in the web interface:
- **STT Latency**: Time to transcribe speech
- **LLM Latency**: Time to generate response
- **TTS Latency**: Time to synthesize speech
- **Total Latency**: End-to-end response time

### Getting Help
1. Check the logs in the server console
2. Verify all models are downloaded
3. Test individual components (STT, LLM, TTS)
4. Check system resources (CPU, memory, disk)

## Model Updates

### Updating Ollama Models
```bash
ollama pull mistral:latest
```

### Updating Piper Voices
```bash
# Download latest voice models
cd ~/.local/share/piper/voices
wget -O en_US-lessac-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx
```

### Updating Whisper Models
```bash
# Faster-whisper models are downloaded automatically
# For whisper.cpp, re-download the model files
```

