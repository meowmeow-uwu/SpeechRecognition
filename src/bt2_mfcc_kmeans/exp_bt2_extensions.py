"""BT2 extensions: Cepstral liftering, PLP-13, Spherical K-Means & distance ablations."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.linalg import solve_toeplitz
from sklearn.cluster import KMeans

from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.features import extract_mfcc_frames
from src.core.vad import extract_speech_segment, frame_signal, get_stable_region

try:
    from src.core.metrics import evaluate_predictions, save_summary_table
except ImportError:
    from src.bt1_fft.run_bt1 import evaluate_predictions, save_summary_table


def bandpass_lifter_weights(n_ceps: int = 12, lifter_l: float = 22.0) -> np.ndarray:
    """Compute sinusoidal bandpass cepstral lifter weights w_n = 1 + (L/2)*sin(pi*n/L)."""
    n_idx = np.arange(1, n_ceps + 1, dtype=np.float64)
    return 1.0 + (lifter_l / 2.0) * np.sin(np.pi * n_idx / lifter_l)


def _hz_to_bark(freq_hz: np.ndarray | float) -> np.ndarray | float:
    return 6.0 * np.arcsinh(np.asarray(freq_hz, dtype=np.float64) / 600.0)


def _bark_to_hz(bark: np.ndarray | float) -> np.ndarray | float:
    return 600.0 * np.sinh(np.asarray(bark, dtype=np.float64) / 6.0)


@lru_cache(maxsize=8)
def _plp_filterbank_and_eql(
    sr: int = 16000,
    n_fft: int = 512,
    n_bark: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Hermansky (1990) Bark critical-band filterbank and equal-loudness curve."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_bark = _hz_to_bark(freqs)
    max_bark = float(_hz_to_bark(sr / 2.0))
    centers_bark = np.linspace(0.0, max_bark, n_bark)

    fb = np.zeros((n_bark, len(freqs)), dtype=np.float64)
    for i, cb in enumerate(centers_bark):
        delta = f_bark - cb
        weights = np.zeros_like(delta)
        left = (delta >= -2.5) & (delta < -0.5)
        mid = (delta >= -0.5) & (delta <= 0.5)
        right = (delta > 0.5) & (delta <= 1.3)
        weights[left] = 10.0 ** (1.0 * (delta[left] + 0.5))
        weights[mid] = 1.0
        weights[right] = 10.0 ** (-2.5 * (delta[right] - 0.5))
        fb[i] = weights

    centers_hz = _bark_to_hz(centers_bark)
    omega = 2.0 * np.pi * np.asarray(centers_hz, dtype=np.float64)
    w2 = omega ** 2
    eql = ((w2 + 56.8e6) * (w2 ** 2)) / (
        ((w2 + 6.3e6) ** 2) * (w2 + 0.38e9) * (1.0 + (omega ** 6) / 9.58e26)
    )
    return fb, eql


def extract_plp_frames(
    y: np.ndarray,
    sr: int = 16000,
    n_plp: int = 13,
    lpc_order: int = 12,
    n_fft: int = 512,
    n_bark: int = 21,
) -> np.ndarray:
    """Extract frame-level PLP cepstral coefficients (Hermansky, JASA 1990)."""
    frames = frame_signal(y, sr=sr, frame_ms=25.0, hop_ms=10.0)
    win = np.hamming(frames.shape[1])
    power_spec = np.abs(np.fft.rfft(frames * win[np.newaxis, :], n=n_fft, axis=1)) ** 2

    fb, eql = _plp_filterbank_and_eql(sr=sr, n_fft=n_fft, n_bark=n_bark)
    auditory_spec = np.maximum((power_spec @ fb.T) * eql[np.newaxis, :], 1e-12) ** 0.33
    auditory_spec[:, 0] = auditory_spec[:, 1]
    auditory_spec[:, -1] = auditory_spec[:, -2]

    full_spec = np.concatenate([auditory_spec, auditory_spec[:, -2:0:-1]], axis=1)
    autocorr_all = np.real(np.fft.ifft(full_spec, axis=1))

    plp_frames = np.zeros((frames.shape[0], n_plp), dtype=np.float64)
    for t in range(frames.shape[0]):
        r = autocorr_all[t, : lpc_order + 1].copy()
        r[0] = max(r[0] * (1.0 + 1e-6), 1e-12)
        lpc_a = solve_toeplitz((r[:-1], r[:-1]), -r[1:])
        gain = max(float(r[0] + np.dot(lpc_a, r[1:])), 1e-12)

        cep = np.zeros(n_plp, dtype=np.float64)
        cep[0] = np.log(gain)
        for m in range(1, n_plp):
            rec_sum = sum((m - k) * lpc_a[k - 1] * cep[m - k] for k in range(1, m))
            cep[m] = -lpc_a[m - 1] - rec_sum / m
        plp_frames[t] = cep

    return plp_frames


def evaluate_frame_feature_kmeans(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    frame_extractor: Callable[[np.ndarray, int], np.ndarray],
    experiment_name: str,
    feature_label: str,
    k_values: list[int],
) -> list[dict[str, object]]:
    """Run Baseline (K=1) and K-Means (K>=2) evaluation for a given frame extractor."""
    train_frames: dict[str, list[np.ndarray]] = defaultdict(list)
    train_means: dict[str, list[np.ndarray]] = defaultdict(list)

    for sample in train_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        frames = frame_extractor(y_stb, sample.sr)
        train_frames[sample.vowel].append(frames)
        train_means[sample.vowel].append(np.mean(frames, axis=0))

    test_vecs: list[tuple[VowelSample, np.ndarray]] = []
    for sample in test_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        frames = frame_extractor(y_stb, sample.sr)
        test_vecs.append((sample, np.mean(frames, axis=0)))

    labels = list(VOWELS)
    rows: list[dict[str, object]] = []

    for k in k_values:
        prototypes: dict[str, np.ndarray] = {}
        for vowel in VOWELS:
            if k == 1:
                prototypes[vowel] = np.mean(train_means[vowel], axis=0)[np.newaxis, :]
            else:
                all_frames = np.vstack(train_frames[vowel])
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(all_frames)
                prototypes[vowel] = np.asarray(km.cluster_centers_, dtype=np.float64)

        records = []
        for sample, test_vec in test_vecs:
            pred = min(
                labels,
                key=lambda v: float(
                    np.min(np.linalg.norm(prototypes[v] - test_vec[np.newaxis, :], axis=1))
                ),
            )
            records.append(
                {
                    "file": sample.filepath.name,
                    "speaker": sample.speaker_id,
                    "true": sample.vowel,
                    "pred": pred,
                }
            )

        accuracy, _ = evaluate_predictions(records, labels=labels, save_csv_path=None)
        correct_count = sum(1 for r in records if r["true"] == r["pred"])
        rows.append(
            {
                "Experiment": experiment_name,
                "Feature": feature_label,
                "Clustering / Distance": "Baseline Mean (Euclidean)" if k == 1 else "K-Means (Euclidean)",
                "Evaluation": "Utterance Mean",
                "K": k,
                "Correct": correct_count,
                "Total": len(records),
                "Accuracy (%)": round(float(accuracy), 2),
            }
        )

    return rows


def main() -> None:
    """Run Experiments 1 & 2: Liftering/No-c0 and PLP-13 vs MFCC-13."""
    output_dir = Path("outputs/bt2")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset("data/NguyenAmHuanLuyen-16k", target_sr=16000)
    test_samples = load_vowel_dataset("data/NguyenAmKiemThu-16k", target_sr=16000)

    lifter_w = bandpass_lifter_weights(n_ceps=12, lifter_l=22.0)
    k_values = [1, 2, 3, 4, 5]

    configs: list[tuple[str, str, Callable[[np.ndarray, int], np.ndarray]]] = [
        (
            "Exp1: Drop c0 & Liftering",
            "MFCC-13 (Baseline)",
            lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13),
        ),
        (
            "Exp1: Drop c0 & Liftering",
            "MFCC-12 (no c0)",
            lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:],
        ),
        (
            "Exp1: Drop c0 & Liftering",
            "MFCC-12 (no c0) + Lifter(L=22)",
            lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:] * lifter_w[np.newaxis, :],
        ),
        (
            "Exp2: PLP-13 vs MFCC-13",
            "PLP-13",
            lambda y, sr: extract_plp_frames(y, sr=sr, n_plp=13),
        ),
        (
            "Exp2: PLP-13 vs MFCC-13",
            "PLP-12 (no c0) + Lifter(L=22)",
            lambda y, sr: extract_plp_frames(y, sr=sr, n_plp=13)[:, 1:] * lifter_w[np.newaxis, :],
        ),
    ]

    all_rows: list[dict[str, object]] = []
    for exp_name, feat_label, extractor in configs:
        all_rows.extend(
            evaluate_frame_feature_kmeans(
                train_samples, test_samples, extractor, exp_name, feat_label, k_values
            )
        )

    save_summary_table(all_rows, output_dir / "ablation_bt2.csv")
    for row in all_rows:
        print(
            f"  {row['Experiment']:26s} | {row['Feature']:30s} | K={row['K']} | "
            f"{row['Correct']}/{row['Total']} ({row['Accuracy (%)']:.2f}%)"
        )


if __name__ == "__main__":
    main()
