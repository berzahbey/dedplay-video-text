FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir faster-whisper flask

WORKDIR /app
COPY transcribe.py /app/transcribe.py

EXPOSE 8049
CMD ["python", "-u", "/app/transcribe.py"]
