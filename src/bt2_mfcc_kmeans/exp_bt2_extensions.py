"""BT2 extensions: Cepstral liftering & dropping c0 ablation (Juang et al., 1987)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.cluster import KMeans

from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.features import extract_mfcc_frames
from src.core.vad import extract_speech_segment, get_stable_region

try:
    from src.core.metrics import evaluate_predictions, save_summary_table
except ImportError:
    from src.bt1_fft.run_bt1 import evaluate_predictions, save_summary_table


def bandpass_lifter_weights(n_ceps: int = 12, lifter_l: float = 22.0) -> np.ndarray:
    """Compute sinusoidal bandpass cepstral lifter weights w_n = 1 + (L/2)*sin(pi*n/L)."""
    n_idx = np.arange(1, n_ceps + 1, dtype=np.float64)
    return 1.0 + (lifter_l / 2.0) * np.sin(np.pi * n_idx / lifter_l)


def evaluate_frame_feature_kmeans(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    frame_extractor: Callable[[np.ndarray, int], np.ndarray],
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
                "Experiment": "Exp1: Drop c0 & Liftering",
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
    """Run Experiment 1: MFCC-13 Baseline vs MFCC-12 (no c0) vs MFCC-12 + Lifter (L=22)."""
    output_dir = Path("outputs/bt2")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset("data/NguyenAmHuanLuyen-16k", target_sr=16000)
    test_samples = load_vowel_dataset("data/NguyenAmKiemThu-16k", target_sr=16000)

    lifter_w = bandpass_lifter_weights(n_ceps=12, lifter_l=22.0)
    k_values = [1, 2, 3, 4, 5]

    configs: list[tuple[str, Callable[[np.ndarray, int], np.ndarray]]] = [
        ("MFCC-13 (Baseline)", lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)),
        ("MFCC-12 (no c0)", lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:]),
        (
            "MFCC-12 (no c0) + Lifter(L=22)",
            lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:] * lifter_w[np.newaxis, :],
        ),
    ]

    all_rows: list[dict[str, object]] = []
    for label, extractor in configs:
        all_rows.extend(
            evaluate_frame_feature_kmeans(
                train_samples, test_samples, extractor, label, k_values
            )
        )

    save_summary_table(all_rows, output_dir / "ablation_bt2.csv")
    for row in all_rows:
        print(
            f"  {row['Feature']:30s} | K={row['K']} | "
            f"{row['Correct']}/{row['Total']} ({row['Accuracy (%)']:.2f}%)"
        )


if __name__ == "__main__":
    main()
