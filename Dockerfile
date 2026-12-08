# Hugging Face Spaces (free CPU tier) / any Docker host
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_MODEL=base

# ffmpeg + fonts for captions (DejaVu Sans)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app.py .
COPY templates ./templates

# HF Spaces serves on $PORT (default 7860); local default is 5000
ENV PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
