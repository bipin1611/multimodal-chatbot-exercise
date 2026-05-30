# Smart Campus Tour & Information Multi-Modal Chatbot

## Project Structure

```
Multimodal-Chatbot/
├── README.md
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── data/
│   ├── knowledge_base.json     # 20 campus location records
│   ├── images/                 # Campus photos
│   ├── audio/                  # Voice queries
│   └── text/                   # FAQ / synthetic text corpus
├── src/                        # Library code (vision, speech, nlp, fusion)
├── models/                     # Trained model artifacts
└── app/                        # Streamlit web application
```

---

## Setup (Docker)

The application is fully containerised. Docker is the only supported setup
path — no local Python, venv, or ffmpeg installation required.

### Prerequisites

- **Docker Desktop** installed and running.
  - Windows: `winget install --id Docker.DockerDesktop`
  - macOS: `brew install --cask docker`
  - Linux: see <https://docs.docker.com/engine/install/>

### Build the image

From the project root:

```powershell
docker build -t bsbi-campus-chatbot:latest .
```

The first build downloads CPU-only PyTorch wheels and takes ~5–10 minutes;
subsequent builds are cached.

### Run the container

```powershell
docker run --rm -p 8501:8501 --name bsbi-chatbot bsbi-campus-chatbot:latest
```

Open <http://localhost:8501> in your browser to use the chatbot interface.

### Stop the container

```powershell
docker stop bsbi-chatbot
```

---

## Notes

- The Dockerfile installs `ffmpeg`, `libsndfile1`, `libgl1`, and `libglib2.0-0`
  inside the image — required by Whisper, librosa, and OpenCV respectively.
- On first launch the container downloads CLIP, DistilBERT-base,
  DistilBERT-SQuAD and Whisper-base weights from HuggingFace (~1 GB total).
  Subsequent launches reuse the in-container cache.
