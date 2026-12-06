# Stage 1: Build React + Vite frontend
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci
COPY webapp/frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 CPU runtime (Hugging Face Spaces Docker SDK, port 7860)
FROM python:3.12-slim

# libgomp1 is required by LightGBM on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first (~200 MB vs ~2.5 GB CUDA), then web deps
COPY requirements-web.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements-web.txt

# Copy only runtime code, models, sample files, figures, and built frontend
COPY src ./src
COPY webapp/backend ./webapp/backend
COPY models ./models
COPY data/samples_messy ./data/samples_messy
COPY data/processed/actionable_insights.csv ./data/processed/actionable_insights.csv
COPY reports/figures ./reports/figures
COPY --from=frontend /frontend/dist ./webapp/frontend/dist

RUN mkdir -p /app/webapp/data/exports /home/user/.cache/huggingface \
    && chown -R user:user /app /home/user/.cache

USER user

ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "python -m uvicorn webapp.backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
