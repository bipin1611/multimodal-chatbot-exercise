"""
Section 3.2 — Audio preprocessing pipeline.

Implements the steps mandated by the assignment brief:
    "Convert audio to Mel frequency cepstral coefficients (MFCCs) or
     appropriate features using Librosa or a similar tool.
     Normalize audio features and pad sequences for batch processing."

Note from the brief: Whisper is used in Section 4.2 as a frozen pretrained
model and consumes raw audio directly — it does *not* need a separate MFCC
pipeline. This module is implemented because (a) the assignment requires it
and (b) the MFCCs are useful evidence to display in the report (Section 3
expects "code snippets and sample outputs that illustrate your preprocessing
steps").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


DEFAULT_SR = 16000          # Whisper's native sample rate
DEFAULT_N_MFCC = 40
DEFAULT_MAX_FRAMES = 200    # ~2 s at 10 ms hop


@dataclass(frozen=True)
class MFCCFeature:
    """Container for a single processed audio clip."""
    path: str
    sr: int
    n_mfcc: int
    duration_sec: float
    mfcc: np.ndarray                # shape (n_mfcc, T_padded)
    mfcc_mean: np.ndarray           # shape (n_mfcc,)
    mfcc_std: np.ndarray            # shape (n_mfcc,)


def load_audio(path: str | Path, sr: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
    """Load an MP3/WAV file, resampling to the target sample rate."""
    waveform, sample_rate = librosa.load(str(path), sr=sr, mono=True)
    return waveform, sample_rate


def extract_mfcc(
    waveform: np.ndarray,
    sr: int = DEFAULT_SR,
    n_mfcc: int = DEFAULT_N_MFCC,
) -> np.ndarray:
    """Compute MFCC matrix of shape (n_mfcc, T)."""
    return librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=n_mfcc)


def normalize_per_coefficient(mfcc: np.ndarray) -> np.ndarray:
    """Per-coefficient z-score normalisation (each row to mean 0, std 1)."""
    mu = mfcc.mean(axis=1, keepdims=True)
    sigma = mfcc.std(axis=1, keepdims=True) + 1e-8
    return (mfcc - mu) / sigma


def pad_or_truncate(
    mfcc: np.ndarray,
    target_frames: int = DEFAULT_MAX_FRAMES,
) -> np.ndarray:
    """Right-pad with zeros (silence) or truncate so every clip has the same
    time dimension. Required for batching."""
    n_mfcc, frames = mfcc.shape
    if frames >= target_frames:
        return mfcc[:, :target_frames]
    padding = np.zeros((n_mfcc, target_frames - frames), dtype=mfcc.dtype)
    return np.concatenate([mfcc, padding], axis=1)


def process_clip(
    path: str | Path,
    sr: int = DEFAULT_SR,
    n_mfcc: int = DEFAULT_N_MFCC,
    target_frames: int = DEFAULT_MAX_FRAMES,
) -> MFCCFeature:
    waveform, sample_rate = load_audio(path, sr=sr)
    mfcc = extract_mfcc(waveform, sr=sample_rate, n_mfcc=n_mfcc)
    mfcc_norm = normalize_per_coefficient(mfcc)
    mfcc_padded = pad_or_truncate(mfcc_norm, target_frames=target_frames)
    return MFCCFeature(
        path=str(path),
        sr=sample_rate,
        n_mfcc=n_mfcc,
        duration_sec=float(librosa.get_duration(y=waveform, sr=sample_rate)),
        mfcc=mfcc_padded,
        mfcc_mean=mfcc.mean(axis=1),
        mfcc_std=mfcc.std(axis=1),
    )


def batch_process(
    paths: list[str | Path],
    sr: int = DEFAULT_SR,
    n_mfcc: int = DEFAULT_N_MFCC,
    target_frames: int = DEFAULT_MAX_FRAMES,
) -> np.ndarray:
    """Return a stacked tensor of shape (N, n_mfcc, target_frames)."""
    features = [
        process_clip(p, sr=sr, n_mfcc=n_mfcc, target_frames=target_frames).mfcc
        for p in paths
    ]
    return np.stack(features, axis=0)
