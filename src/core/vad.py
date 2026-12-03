"""Voice Activity Detection (VAD) utilities using normalized STE and ZCR."""

from __future__ import annotations

import numpy as np


def frame_signal(
    y: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Split a 1D audio signal into overlapping frames.

    At ``sr=16000``, ``frame_ms=25.0`` and ``hop_ms=10.0`` produce
    ``win_len=400`` and ``hop_len=160`` samples per frame.
    """
    signal = np.asarray(y, dtype=np.float64).ravel()
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")

    win_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))

    if signal.size == 0:
        return np.zeros((1, win_len), dtype=np.float64)

    if signal.size < win_len:
        padded = np.zeros(win_len, dtype=np.float64)
        padded[: signal.size] = signal
        return padded[np.newaxis, :]

    frames = np.lib.stride_tricks.sliding_window_view(signal, win_len)[::hop_len]
    return np.array(frames, dtype=np.float64, copy=True)


def compute_ste_zcr(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized Short-Time Energy (STE) and Zero-Crossing Rate (ZCR)."""
    frames_arr = np.asarray(frames, dtype=np.float64)
    if frames_arr.ndim != 2:
        raise ValueError(f"Expected 2D frames array, got shape {frames_arr.shape}.")

    raw_ste = np.mean(frames_arr ** 2, axis=1)
    max_ste = float(np.max(raw_ste)) if raw_ste.size > 0 else 0.0
    ste = raw_ste / max_ste if max_ste > 1e-12 else np.zeros_like(raw_ste)

    if frames_arr.shape[1] < 2:
        zcr = np.zeros(frames_arr.shape[0], dtype=np.float64)
    else:
        sign_changes = np.abs(np.diff(np.signbit(frames_arr).astype(np.int8), axis=1))
        zcr = np.mean(sign_changes, axis=1, dtype=np.float64)

    return ste, zcr


def extract_speech_segment(
    y: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    n_noise_frames: int = 5,
    max_zcr_extend: int = 15,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract the active speech segment using dual-threshold STE and ZCR extension.

    Background noise is estimated from the first ``n_noise_frames`` frames to form
    low/high energy thresholds (``t_low``, ``t_high``), followed by outward expansion
    using ZCR for up to ``max_zcr_extend`` frames to retain onset/offset consonants.
    """
    signal = np.asarray(y, dtype=np.float64).ravel()
    if signal.size == 0:
        return signal.copy(), (0, 0)

    if float(np.max(np.abs(signal))) <= 1e-12:
        return signal.copy(), (0, int(signal.size))

    win_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))

    frames = frame_signal(signal, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)
    ste, zcr = compute_ste_zcr(frames)

    n_noise = max(1, min(n_noise_frames, len(ste)))
    noise_ste_mean = float(np.mean(ste[:n_noise]))
    noise_ste_std = float(np.std(ste[:n_noise]))
    noise_zcr_mean = float(np.mean(zcr[:n_noise]))
    noise_zcr_std = float(np.std(zcr[:n_noise]))

    t_low = min(max(noise_ste_mean + 3.0 * noise_ste_std, 0.01), 0.15)
    t_high = min(max(noise_ste_mean + 6.0 * noise_ste_std, 0.05, 3.0 * t_low), 0.35)

    high_indices = np.where(ste >= t_high)[0]
    if high_indices.size == 0:
        high_indices = np.array([int(np.argmax(ste))], dtype=np.int64)

    start_frame = int(high_indices[0])
    end_frame = int(high_indices[-1])

    while start_frame > 0 and ste[start_frame - 1] >= t_low:
        start_frame -= 1
    while end_frame < len(ste) - 1 and ste[end_frame + 1] >= t_low:
        end_frame += 1

    zcr_thresh = max(noise_zcr_mean + 2.0 * noise_zcr_std, 0.25)
    ste_floor = min(noise_ste_mean + noise_ste_std, 0.005)

    orig_start, orig_end = start_frame, end_frame
    for idx in range(orig_start - 1, max(-1, orig_start - max_zcr_extend - 1), -1):
        if zcr[idx] > zcr_thresh and ste[idx] > ste_floor:
            start_frame = idx
        else:
            break

    for idx in range(orig_end + 1, min(len(ste), orig_end + max_zcr_extend + 1)):
        if zcr[idx] > zcr_thresh and ste[idx] > ste_floor:
            end_frame = idx
        else:
            break

    start_idx = max(0, start_frame * hop_len)
    end_idx = min(int(signal.size), end_frame * hop_len + win_len)
    if end_idx <= start_idx:
        return signal.copy(), (0, int(signal.size))

    return signal[start_idx:end_idx], (start_idx, end_idx)


def get_stable_region(y_active: np.ndarray) -> np.ndarray:
    """Return the middle third ``[N//3 : 2*(N//3)]`` of an active speech segment."""
    segment = np.asarray(y_active).ravel()
    n_samples = segment.size
    if n_samples < 3:
        return segment.copy()
    third = n_samples // 3
    return segment[third : 2 * third]
