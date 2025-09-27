FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    espeak-ng \
    espeak-ng-data \
    libespeak-ng1 \
    gcc \
    g++ \
    make \
    libc6-dev \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Piper TTS
RUN mkdir -p /tmp/piper && \
    cd /tmp/piper && \
    wget https://github.com/rhasspy/piper/releases/download/v1.2.0/piper_amd64.tar.gz && \
    tar -xzf piper_amd64.tar.gz && \
    chmod +x piper/piper && \
    mv piper /usr/local/bin/piper-dir && \
    ln -s /usr/local/bin/piper-dir/piper /usr/local/bin/piper && \
    rm -rf /tmp/piper

# Create models directory and download default voice
RUN mkdir -p /app/models && \
    cd /app/models && \
    wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx && \
    wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json && \
    mv en_US-lessac-medium.onnx.json en_US-lessac-medium.json && \
    chmod 644 /app/models/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Clean up build dependencies to reduce image size
RUN apt-get purge -y gcc g++ make libc6-dev \
    && apt-get autoremove -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy application code
COPY . .

# Create non-root user and set proper ownership
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app && \
    chown -R appuser:appuser /usr/local/bin/piper-dir
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
