FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (do not pull the default CUDA wheel)
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/.cache/huggingface
ENV HF_HUB_CACHE=/app/.cache/huggingface/hub
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV TOKENIZERS_PARALLELISM=false
ENV NOLLM_THREADS=2
ENV PYTHONUNBUFFERED=1

# Pre-download public models into the image so the first visitor is not blocked by Hub downloads.
# (bge-small, MiniLM cross-encoder, GLiNER2 — all ungated.)
COPY models.py ./
RUN python3 -c "import models; models.get(); print('models cached')"

COPY app.py engine.py catalog.py apps.py cards.py cards_ui.py workflow.py ./
COPY data ./data
COPY .streamlit ./.streamlit

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.port=8501", \
    "--server.address=0.0.0.0", \
    "--server.headless=true", \
    "--browser.gatherUsageStats=false"]
