# syntax=docker/dockerfile:1
FROM python:3.11-slim

# ── System deps ────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Python deps (layer-cached unless requirements.txt changes) ─────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────
COPY . .

# ── Create persistent volume directories ──────────────────────────────────
RUN mkdir -p /app/instance /app/checkpoints /app/results

# ── Port ───────────────────────────────────────────────────────────────────
EXPOSE 5000

# ── Entry point ────────────────────────────────────────────────────────────
# Run with eventlet worker for SocketIO support
CMD ["python", "app.py"]
