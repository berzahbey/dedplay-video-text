# Multi-stage build for smaller final image
FROM python:3.11-slim AS builder

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir --user -r /tmp/requirements.txt

# Final stage
FROM python:3.11-slim

# Install runtime dependencies only
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy Python packages from builder
COPY --from=builder /root/.local /root/.local

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app /data/metube /data/manual/uploads /data/output /models /tmp/transcribe_work && \
    chown -R appuser:appuser /app /data /models /tmp/transcribe_work

WORKDIR /app

# Copy application code
COPY --chown=appuser:appuser transcribe.py config.py epub_generator.py ./

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8049

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8049/api/health', timeout=5)" || exit 1

# Run application
CMD ["python", "-u", "/app/transcribe.py"]