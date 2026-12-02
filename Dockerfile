# Stage 1: Official Deno binary for yt-dlp JavaScript signature solving
FROM denoland/deno:bin AS deno-bin

# Stage 2: Lightweight Python 3.11 runtime with FFmpeg + Noto Indic fonts
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WHISPER_MODEL_SIZE=tiny \
    WHISPER_COMPUTE_TYPE=int8 \
    WHISPER_CPU_THREADS=2 \
    FFMPEG_THREADS=2 \
    FFMPEG_PRESET=veryfast \
    FFMPEG_TIMEOUT=300 \
    AUDIO_EXTRACT_TIMEOUT=120 \
    MAX_UPLOAD_MB=150 \
    AUTO_CLEANUP_ENABLED=true \
    SOURCE_VIDEO_TTL_HOURS=24 \
    GENERATED_CLIP_TTL_HOURS=48 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

COPY --from=deno-bin /deno /usr/local/bin/deno

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fontconfig \
    fonts-noto-core \
    ca-certificates \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY backend/ /app/
RUN mkdir -p /app/downloads /app/processed

EXPOSE 8000

# Strictly 1 worker required because TaskManager stores job queue/status in memory
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
