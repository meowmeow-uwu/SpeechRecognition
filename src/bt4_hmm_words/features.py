"""Segment isolated words and return one MFCC observation per audio frame."""

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, sosfiltfilt


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 400  # 25 ms
HOP_SAMPLES = 160    # 10 ms
FEATURE_COUNT = 39
SPEECH_BAND = (100, 3900)
BANDPASS = butter(3, SPEECH_BAND, btype="bandpass", fs=SAMPLE_RATE, output="sos")


@dataclass(frozen=True)
class WordFeatures:
    frames: np.ndarray
    speech_start: int
    speech_end: int


def read_signal(path: Path) -> np.ndarray:
    rate, pcm = wavfile.read(path)
    if rate != SAMPLE_RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
        signal, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, dtype=np.float64)
    else:
        signal = pcm.astype(np.float64) / 32768.0
    return signal - signal.mean()


def speech_bounds(signal: np.ndarray) -> tuple[int, int]:
    """Trim outer silence by RMS. Keep gaps inside the word and pad both ends."""
    if signal.size < WINDOW_SAMPLES:
        raise ValueError("WAV is shorter than 25 ms")
    frames = np.lib.stride_tricks.sliding_window_view(signal, WINDOW_SAMPLES)[::HOP_SAMPLES]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = float(rms.max())
    if peak <= 1e-5:
        raise ValueError("WAV has no detectable signal")
    noise = float(np.quantile(rms, 0.2))
    threshold = max(peak * 0.025, min(3 * noise, peak * 0.10))
    active = rms >= threshold
    # Two adjacent active frames reject brief impulses in the outer silence.
    pairs = np.flatnonzero(active[:-1] & active[1:])
    if not pairs.size:
        raise ValueError("WAV has no sustained active speech segment")
    margin = 6 * HOP_SAMPLES
    start = max(0, int(pairs[0]) * HOP_SAMPLES - margin)
    end = min(signal.size, (int(pairs[-1]) + 1) * HOP_SAMPLES + WINDOW_SAMPLES + margin)
    return start, end


def extract_features(path: Path) -> WordFeatures:
    signal = read_signal(path)
    if len(signal) < 512:
        raise ValueError(f"Audio is shorter than one FFT frame: {path}")
    signal = sosfiltfilt(BANDPASS, signal)
    start, end = speech_bounds(signal)
    speech = lfilter([1.0, -0.97], [1.0], signal[start:end])
    if speech.size < 512:
        raise ValueError(f"Speech segment too short: {path}")
    mfcc = librosa.feature.mfcc(
        y=speech, sr=SAMPLE_RATE, n_mfcc=13, n_mels=40,
        n_fft=512, win_length=WINDOW_SAMPLES, hop_length=HOP_SAMPLES,
        window="hamming", center=False, power=2.0,
    )
    mfcc[1:] -= mfcc[1:].mean(axis=1, keepdims=True)
    # Nearest extension keeps the same number of frames for both derivatives.
    delta = librosa.feature.delta(mfcc, width=9, order=1, mode="nearest")
    delta2 = librosa.feature.delta(mfcc, width=9, order=2, mode="nearest")
    frames = np.ascontiguousarray(np.concatenate((mfcc, delta, delta2)).T)
    if not np.isfinite(frames).all():
        raise ValueError(f"Non-finite MFCC values: {path}")
    return WordFeatures(frames, start, end)
