# Medical Triage Nurse — OpenEnv Environment
# Compatible with Hugging Face Spaces (runs on port 7860).
#
# Build:  docker build -t medical-triage-env .
# Run:    docker run -p 7860:7860 medical-triage-env
# Test:   curl -X POST http://localhost:7860/reset -H 'Content-Type: application/json' -d '{}'

FROM python:3.11-slim

# Non-root user for HF Spaces compatibility
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY models.py .
COPY server/ ./server/

# HF Spaces expects port 7860
EXPOSE 7860

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=10s --timeout=5s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
