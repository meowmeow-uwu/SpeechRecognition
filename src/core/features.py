"""Feature extraction utilities for FFT spectra and MFCC (+ delta / delta2)."""

from __future__ import annotations

import librosa
import numpy as np

from src.core.vad import frame_signal


def extract_fft_vector(
    y_stable: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
) -> np.ndarray:
    """Extract an L2-normalized average FFT magnitude vector from a stable region.

    Steps:
    1. Frame ``y_stable`` into overlapping 25ms windows with 10ms hop.
    2. Apply a Hamming window to each frame.
    3. Compute ``np.abs(np.fft.fft(..., n=n_fft))`` and average over frames.
    4. Apply L2 normalization.
    """
    if n_fft <= 0:
        raise ValueError(f"n_fft must be positive, got {n_fft}.")

    frames = frame_signal(y_stable, sr=sr, frame_ms=25.0, hop_ms=10.0)
    win_len = frames.shape[1]
    hamming_win = np.hamming(win_len)
    windowed_frames = frames * hamming_win[np.newaxis, :]

    fft_mag = np.abs(np.fft.fft(windowed_frames, n=n_fft, axis=1))
    fft_vec = np.mean(fft_mag, axis=0)

    norm = float(np.linalg.norm(fft_vec))
    if norm > 1e-12:
        fft_vec = fft_vec / norm

    return np.asarray(fft_vec, dtype=np.float64)


def extract_mfcc_frames(
    y: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 13,
) -> np.ndarray:
    """Extract frame-level MFCC features of shape ``(M_frames, n_mfcc)``.

    Supports ``n_mfcc`` in ``{13, 26, 39}`` by appending first-order ``delta``
    (for 26 and 39) and second-order ``delta2`` (for 39). Safely adjusts the
    delta ``width`` parameter when ``n_frames < 9``.
    """
    if n_mfcc not in (13, 26, 39):
        raise ValueError(f"n_mfcc must be 13, 26, or 39, got {n_mfcc}.")

    signal = np.asarray(y, dtype=np.float64).ravel()
    win_length = max(1, int(round(sr * 0.025)))
    hop_length = max(1, int(round(sr * 0.010)))
    n_fft = max(512, win_length)

    if signal.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[: signal.size] = signal
        signal = padded

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=13,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
    )

    if n_mfcc == 13:
        return np.asarray(mfcc.T, dtype=np.float64)

    n_frames = mfcc.shape[1]
    if n_frames < 3:
        delta1 = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        width = min(9, n_frames)
        if width % 2 == 0:
            width -= 1
        width = max(3, width)

        delta1 = librosa.feature.delta(mfcc, width=width, order=1)
        if n_mfcc == 39:
            delta2 = librosa.feature.delta(mfcc, width=width, order=2)

    if n_mfcc == 26:
        features = np.vstack([mfcc, delta1])
    else:
        features = np.vstack([mfcc, delta1, delta2])

    return np.asarray(features.T, dtype=np.float64)


def extract_mfcc_vector(
    y_stable: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 13,
) -> np.ndarray:
    """Extract a single 1D MFCC summary vector by averaging frames over time."""
    mfcc_frames = extract_mfcc_frames(y_stable, sr=sr, n_mfcc=n_mfcc)
    return np.asarray(np.mean(mfcc_frames, axis=0), dtype=np.float64)
