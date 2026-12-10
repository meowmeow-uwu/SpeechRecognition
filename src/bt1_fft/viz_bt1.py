"""Generate Task 2.1 (VAD demo) and Task 2.2 (2D FFT scatter) visualizations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np

from src.core.dataset_vowels import VOWELS, load_vowel_dataset
from src.core.features import extract_fft_vector
from src.core.plotting import plot_2d_vowel_clusters, plot_vad_segmentation
from src.core.vad import (
    compute_ste_zcr,
    extract_speech_segment,
    frame_signal,
    get_stable_region,
)


def generate_vad_demo(
    wav_path: Path = Path("data/NguyenAmHuanLuyen-16k/01MDA/a.wav"),
    save_path: Path = Path("outputs/bt1/vad_segmentation_demo.png"),
) -> None:
    """Plot waveform, VAD active segment, middle-third stable region, and STE contour."""
    y_raw, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    frames = frame_signal(y_raw, sr=sr, frame_ms=25.0, hop_ms=10.0)
    ste, _ = compute_ste_zcr(frames)

    y_active, (act_start, act_end) = extract_speech_segment(y_raw, sr=sr)
    third = len(y_active) // 3
    stable_range = (act_start + third, act_start + 2 * third)

    speaker_label = wav_path.parent.name
    plot_vad_segmentation(
        y_raw=y_raw,
        sr=sr,
        ste=ste,
        active_range=(act_start, act_end),
        stable_range=stable_range,
        save_path=save_path,
        title=f"Minh họa Phân đoạn VAD & Vùng 1/3 Giữa Ổn định ({speaker_label}/{wav_path.name})",
    )


def generate_fft_2d_scatter(
    train_dir: Path = Path("data/NguyenAmHuanLuyen-16k"),
    n_fft: int = 512,
    save_path: Path = Path("outputs/bt1/scatter_2d_bt1_fft.png"),
) -> None:
    """Plot 2D distribution of training FFT vectors at Formant F1 (~500 Hz) and F2 (~1800 Hz)."""
    sr = 16000
    train_samples = load_vowel_dataset(train_dir, target_sr=sr)

    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in train_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        grouped[sample.vowel].append(extract_fft_vector(y_stb, sr=sample.sr, n_fft=n_fft))

    points_by_vowel = {v: np.vstack(grouped[v]) for v in VOWELS}
    centers_by_vowel = {v: np.mean(points_by_vowel[v], axis=0) for v in VOWELS}

    bin_f1 = round(500 * n_fft / sr)
    bin_f2 = round(1800 * n_fft / sr)
    hz_f1 = bin_f1 * sr / n_fft
    hz_f2 = bin_f2 * sr / n_fft

    plot_2d_vowel_clusters(
        points_by_vowel=points_by_vowel,
        centers_by_vowel=centers_by_vowel,
        dim_x=bin_f1,
        dim_y=bin_f2,
        xlabel=f"Biên độ phổ FFT tại bin {bin_f1} (~{hz_f1:.1f} Hz, vùng F1)",
        ylabel=f"Biên độ phổ FFT tại bin {bin_f2} (~{hz_f2:.1f} Hz, vùng F2)",
        title=f"Phân bố 2D Phổ FFT Tập Huấn luyện (N_FFT = {n_fft}, {len(train_samples)} mẫu)",
        save_path=save_path,
    )


def main() -> None:
    generate_vad_demo()
    generate_fft_2d_scatter()
    print("[BT1-Viz] Saved vad_segmentation_demo.png and scatter_2d_bt1_fft.png")


if __name__ == "__main__":
    main()
