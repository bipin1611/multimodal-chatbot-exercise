# =============================================================================
# Smart Campus Tour & Information Multi-Modal Chatbot
# Section 6.3 — Containerised application
#
# Assignment requirement:
#   "Your Dockerfile should specify the base Python image, install all
#    dependencies from a requirements.txt, copy your application files, and
#    define the Streamlit run command as the entry point."
# =============================================================================

# ----- Base image ------------------------------------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

# ----- System packages -------------------------------------------------------
# ffmpeg     : required by Whisper to decode audio
# libsndfile : required by librosa/soundfile
# libgl1, libglib2.0-0 : required by opencv-python
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ----- Python dependencies ---------------------------------------------------
# Install CPU-only PyTorch first to keep image size small (~1.5 GB savings vs
# CUDA wheels). The torch lines in requirements.txt will then be satisfied
# without a re-download.
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install \
        torch==2.3.1 \
        torchvision==0.18.1 \
        torchaudio==2.3.1 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# ----- Application files -----------------------------------------------------
COPY app/    ./app/
COPY src/    ./src/
COPY data/   ./data/
COPY scripts/ ./scripts/
COPY models/  ./models/

# On first launch the container additionally downloads the pretrained
# HuggingFace weights (CLIP, DistilBERT-base, DistilBERT-SQuAD) and Whisper-base
# from the public cache (~1 GB total). Subsequent runs use the on-disk cache.

# ----- Networking & health ---------------------------------------------------
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ----- Entry point (Streamlit, per Section 6.3) ------------------------------
ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", \
            "--server.port=8501", "--server.address=0.0.0.0"]
