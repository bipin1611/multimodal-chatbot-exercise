"""
Environment Verification Script
================================
Section 1 (10%) of the assignment requires "screenshots or terminal output
demonstrating your setup and dependency installation."

Running this script prints the version of every package mandated by the
assignment brief plus a couple of supporting libraries. Capture the output
as a screenshot and save it under ``docs/section1_env_evidence.png``.

Usage:
    python scripts/verify_environment.py
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from typing import Optional


# (display_name, importable_module_name, assignment_requirement_reference)
PACKAGES: list[tuple[str, str, str]] = [
    ("PyTorch",              "torch",              "Section 1 — Deep learning"),
    ("TorchVision",          "torchvision",        "Section 1 — Deep learning"),
    ("TorchAudio",           "torchaudio",         "Section 1 — Audio support"),
    ("Transformers (HF)",    "transformers",       "Section 1 — Language models"),
    ("Datasets (HF)",        "datasets",           "Section 5 — Training utilities"),
    ("Accelerate (HF)",      "accelerate",         "Section 5 — Training utilities"),
    ("OpenCV",               "cv2",                "Section 1 — Image processing"),
    ("Pillow",               "PIL",                "Section 3 — Image pipeline"),
    ("Whisper",              "whisper",            "Section 1 — Speech-to-text"),
    ("SpeechRecognition",    "speech_recognition", "Section 1 — Speech-to-text"),
    ("Librosa",              "librosa",            "Section 1 — Audio features"),
    ("SoundFile",            "soundfile",          "Section 3 — Audio I/O"),
    ("gTTS",                 "gtts",               "Section 2.2 — Synthetic voice"),
    ("FAISS",                "faiss",              "Section 4.1 — Vector search"),
    ("Streamlit",            "streamlit",          "Section 1 — User interface"),
    ("NumPy",                "numpy",              "All sections"),
    ("Pandas",               "pandas",             "Section 2 — Data exploration"),
    ("Matplotlib",           "matplotlib",         "Sections 2, 5 — Plots"),
    ("scikit-learn",         "sklearn",            "Section 5 — Metrics"),
    ("jiwer",                "jiwer",              "Section 5 — Word Error Rate"),
]


def get_version(module_name: str) -> Optional[str]:
    """Import a module and return its __version__, or None on failure."""
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:                # noqa: BLE001
        return f"NOT INSTALLED ({type(exc).__name__})"
    return getattr(mod, "__version__", "version-unknown")


def check_ffmpeg() -> str:
    """Whisper depends on the ffmpeg system binary."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return "NOT FOUND on PATH  (Whisper will fail to decode audio)"
    try:
        out = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True, text=True, timeout=5,
        )
        first_line = out.stdout.splitlines()[0] if out.stdout else "(no output)"
        return f"{ffmpeg_path}\n           {first_line}"
    except Exception as exc:                # noqa: BLE001
        return f"{ffmpeg_path} (failed to query: {exc})"


def check_torch_device() -> str:
    """Report CPU vs CUDA so the screenshot shows compute capability."""
    try:
        import torch
    except Exception:
        return "torch not importable"
    if torch.cuda.is_available():
        return f"CUDA available — device: {torch.cuda.get_device_name(0)}"
    return "CPU only (no CUDA)"


def main() -> int:
    print("=" * 72)
    print("  Multi-Modal Chatbot — Environment Verification")
    print("=" * 72)
    print(f"  Python   : {sys.version.split()[0]}  ({sys.executable})")
    print(f"  Platform : {platform.system()} {platform.release()} "
          f"({platform.machine()})")
    print(f"  Compute  : {check_torch_device()}")
    print(f"  ffmpeg   : {check_ffmpeg()}")
    print("-" * 72)
    print(f"  {'Package':<22}{'Version':<18}Required for")
    print("-" * 72)

    all_ok = True
    for display_name, module_name, requirement in PACKAGES:
        version = get_version(module_name)
        if version and "NOT INSTALLED" in version:
            all_ok = False
        print(f"  {display_name:<22}{(version or '?'):<18}{requirement}")

    print("=" * 72)
    if all_ok:
        print("  All assignment-mandated packages are importable.")
        return 0
    print("  One or more packages are missing. Run `pip install -r "
          "requirements.txt` and re-run this script.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
