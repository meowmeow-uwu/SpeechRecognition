"""Exact Best Quan feature pipeline for BT4 52-word HMM recognition.

Locked configuration (80.77% 5-fold GroupKFold CV across 3 seeds):
  - Framing: 25ms window, 10ms hop, center=False
  - DC removal: per_frame mean subtraction
  - VAD: Var_B_STE (adaptive dual-threshold log-STE, gap merge <= 100ms)
  - Spectrum: Hamming window + 512-pt rFFT power spectrum
  - Mel bank: 40 Slaney filters (htk=False), log10 power (top_db=None), DCT-II ortho (c0..c12)
  - Dynamics: Savitzky-Golay width=5, mode='nearest', order=1 (delta) & order=2 (delta2) -> 39 dims
  - Normalization: utterance-level cepstral mean subtraction (utt_cmn)
  - Train-only augmentation: speed perturbation (0.9x, 1.1x via resample_poly)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from librosa.filters import mel as librosa_mel
from scipy.fft import dct
from scipy.signal import resample_poly, savgol_filter


SR = 16000
FRAME_MS = 25.0
HOP_MS = 10.0
N_FFT = 512
N_MELS = 40
N_STATIC = 13
DELTA_WIDTH = 5
SPEED_FACTORS: tuple[float, ...] = (0.9, 1.1)


class FeatureGuardError(ValueError):
    """Raised when an utterance is too short or contains no active speech."""


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """Apply train-only speed perturbation using rational polyphase resampling."""
    if factor == 1.0:
        return x
    return np.asarray(resample_poly(x, 10, round(10 * factor)), dtype=np.float64)


def _mask_to_merged_span(
    mask: np.ndarray,
    hop_ms: float = HOP_MS,
    min_silence_ms: float = 100.0,
) -> tuple[int, int] | None:
    if not np.any(mask):
        return None
    max_gap_frames = int(round(min_silence_ms / hop_ms))
    m = mask.copy()
    idx = np.where(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < (b - a) <= max_gap_frames + 1:
            m[a : b + 1] = True
    padded = np.r_[False, m, False]
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1
    lengths = ends - starts + 1
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


def vad_var_b_ste(
    frames: np.ndarray,
    hop_ms: float = HOP_MS,
    min_silence_ms: float = 100.0,
) -> slice:
    """Adaptive dual-threshold log-STE endpoint detector (Var_B_STE)."""
    ste = np.mean(frames ** 2, axis=1)
    log_ste = np.log10(ste + 1e-12)

    n_edge = min(8, max(3, len(frames) // 10))
    sil_ste = np.concatenate([log_ste[:n_edge], log_ste[-n_edge:]])
    noise_mu = float(np.median(sil_ste))
    peak_ste = float(np.percentile(log_ste, 95))
    dyn = max(peak_ste - noise_mu, 0.5)
    t_upper = noise_mu + 0.35 * dyn
    t_lower = noise_mu + 0.15 * dyn

    active = log_ste >= t_upper
    ste_span = _mask_to_merged_span(active, hop_ms=hop_ms, min_silence_ms=min_silence_ms)
    if ste_span is None:
        return slice(0, len(frames))

    s0, e0 = ste_span
    while s0 > 0 and log_ste[s0 - 1] >= t_lower:
        s0 -= 1
    while e0 + 1 < len(log_ste) and log_ste[e0 + 1] >= t_lower:
        e0 += 1
    return slice(s0, e0 + 1)


@lru_cache(maxsize=16)
def _mel_bank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    return librosa_mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        htk=False,
        norm="slaney",
        dtype=np.float64,
    )


def extract_bt4_mfcc39(
    signal: np.ndarray,
    sr: int = SR,
    speed: float = 1.0,
    apply_utt_cmn: bool = True,
) -> np.ndarray:
    """Extract Best Quan MFCC-39 sequence (T, 39) with Var_B_STE + per_frame DC + utt_cmn."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    if speed != 1.0:
        x = speed_perturb(x, speed)

    win = int(round(FRAME_MS * sr / 1000.0))
    hop = int(round(HOP_MS * sr / 1000.0))
    if x.size < win:
        padded = np.zeros(win, dtype=np.float64)
        padded[: x.size] = x
        x = padded

    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames[vad_var_b_ste(frames, hop_ms=HOP_MS)]

    window = np.hamming(frames.shape[1])
    n_fft = max(N_FFT, frames.shape[1])
    mag = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1))

    weights = _mel_bank(sr=sr, n_fft=n_fft, n_mels=N_MELS)
    logmel = 10.0 * np.log10(np.maximum((mag ** 2) @ weights.T, 1e-10))
    static = dct(logmel, type=2, norm="ortho", axis=1)[:, :N_STATIC]

    d1 = savgol_filter(static, DELTA_WIDTH, 1, deriv=1, axis=0, mode="nearest")
    d2 = savgol_filter(static, DELTA_WIDTH, 2, deriv=2, axis=0, mode="nearest")
    feats = np.concatenate([static, d1, d2], axis=1)

    if apply_utt_cmn:
        feats = feats - feats.mean(axis=0)
    return np.asarray(feats, dtype=np.float64)
