FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
RUN useradd -m -u 1000 appuser && mkdir -p /app /data/metube /data/manual/uploads /data/output /models /tmp/transcribe_work && chown -R appuser:appuser /app /data /models /tmp/transcribe_work
WORKDIR /app
COPY --chown=appuser:appuser transcribe.py epub_generator.py config.py text_cleanup.py word_check.py pdf_generator.py index.html icon.png ./
USER appuser
EXPOSE 8049
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8049/api/health', timeout=5)" || exit 1
CMD ["python", "-u", "/app/transcribe.py"]
