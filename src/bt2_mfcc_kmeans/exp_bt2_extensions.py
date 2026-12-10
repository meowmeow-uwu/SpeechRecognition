"""BT2 extensions: Cepstral liftering, PLP-13, Spherical K-Means & distance ablations."""

from __future__ import annotations

from collections import Counter, defaultdict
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


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return arr / norms


def _cluster_distance(
    vec: np.ndarray,
    centers: np.ndarray,
    variances: np.ndarray,
    distance_mode: str,
) -> float:
    """Compute minimum distance from a 1D vector to a vowel's cluster centers."""
    if distance_mode == "spherical_cosine":
        v_norm = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return float(np.min(1.0 - centers @ v_norm))
    if distance_mode == "mahalanobis":
        diff_sq = (centers - vec[np.newaxis, :]) ** 2
        return float(np.min(np.sqrt(np.sum(diff_sq / variances, axis=1))))
    return float(np.min(np.linalg.norm(centers - vec[np.newaxis, :], axis=1)))


def evaluate_frame_feature_kmeans(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    frame_extractor: Callable[[np.ndarray, int], np.ndarray],
    experiment_name: str,
    feature_label: str,
    k_values: list[int],
    distance_mode: str = "euclidean",
    evaluation_mode: str = "mean",
) -> list[dict[str, object]]:
    """Run Baseline (K=1) and K-Means (K>=2) with configurable distance and voting."""
    spherical = distance_mode == "spherical_cosine"
    train_frames: dict[str, list[np.ndarray]] = defaultdict(list)
    train_means: dict[str, list[np.ndarray]] = defaultdict(list)

    for sample in train_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        frames = frame_extractor(y_stb, sample.sr)
        if spherical:
            frames = _l2_normalize_rows(frames)
        train_frames[sample.vowel].append(frames)
        train_means[sample.vowel].append(np.mean(frames, axis=0))

    test_data: list[tuple[VowelSample, np.ndarray]] = []
    for sample in test_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        frames = frame_extractor(y_stb, sample.sr)
        if spherical:
            frames = _l2_normalize_rows(frames)
        test_data.append((sample, frames))

    dist_label_map = {
        "euclidean": "Euclidean",
        "spherical_cosine": "Spherical K-Means (Cosine)",
        "mahalanobis": "Mahalanobis (Diag Var)",
    }
    eval_label = "Frame Majority Voting" if evaluation_mode == "majority_vote" else "Utterance Mean"
    labels = list(VOWELS)
    rows: list[dict[str, object]] = []

    for k in k_values:
        prototypes: dict[str, np.ndarray] = {}
        variances: dict[str, np.ndarray] = {}

        for vowel in VOWELS:
            all_frames = np.vstack(train_frames[vowel])
            global_var = np.var(all_frames, axis=0) + 1e-4

            if k == 1:
                center = np.mean(train_means[vowel], axis=0)[np.newaxis, :]
                prototypes[vowel] = _l2_normalize_rows(center) if spherical else center
                variances[vowel] = global_var[np.newaxis, :]
            else:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(all_frames)
                centers = np.asarray(km.cluster_centers_, dtype=np.float64)
                prototypes[vowel] = _l2_normalize_rows(centers) if spherical else centers

                cluster_vars = []
                for ci in range(k):
                    pts = all_frames[km.labels_ == ci]
                    cluster_vars.append(
                        (np.var(pts, axis=0) + 1e-4) if pts.shape[0] > 1 else global_var
                    )
                variances[vowel] = np.asarray(cluster_vars, dtype=np.float64)

        records = []
        for sample, frames in test_data:
            if evaluation_mode == "majority_vote":
                votes: Counter[str] = Counter()
                for frame_vec in frames:
                    frame_pred = min(
                        labels,
                        key=lambda v: _cluster_distance(
                            frame_vec, prototypes[v], variances[v], distance_mode
                        ),
                    )
                    votes[frame_pred] += 1
                pred = votes.most_common(1)[0][0]
            else:
                test_vec = np.mean(frames, axis=0)
                pred = min(
                    labels,
                    key=lambda v: _cluster_distance(
                        test_vec, prototypes[v], variances[v], distance_mode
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
        cluster_desc = (
            f"Baseline ({dist_label_map[distance_mode]})"
            if k == 1
            else f"K-Means ({dist_label_map[distance_mode]})"
        )
        rows.append(
            {
                "Experiment": experiment_name,
                "Feature": feature_label,
                "Clustering / Distance": cluster_desc,
                "Evaluation": eval_label,
                "K": k,
                "Correct": correct_count,
                "Total": len(records),
                "Accuracy (%)": round(float(accuracy), 2),
            }
        )

    return rows


def main() -> None:
    """Run all three BT2 extension experiments and save ablation_bt2.csv."""
    output_dir = Path("outputs/bt2")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset("data/NguyenAmHuanLuyen-16k", target_sr=16000)
    test_samples = load_vowel_dataset("data/NguyenAmKiemThu-16k", target_sr=16000)

    lifter_w = bandpass_lifter_weights(n_ceps=12, lifter_l=22.0)
    k_values = [1, 2, 3, 4, 5]

    mfcc13 = lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)
    mfcc12 = lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:]
    mfcc12_lift = (
        lambda y, sr: extract_mfcc_frames(y, sr=sr, n_mfcc=13)[:, 1:] * lifter_w[np.newaxis, :]
    )
    plp13 = lambda y, sr: extract_plp_frames(y, sr=sr, n_plp=13)
    plp12_lift = (
        lambda y, sr: extract_plp_frames(y, sr=sr, n_plp=13)[:, 1:] * lifter_w[np.newaxis, :]
    )

    runs: list[tuple[str, str, Callable[[np.ndarray, int], np.ndarray], str, str]] = [
        ("Exp1: Drop c0 & Liftering", "MFCC-13 (Baseline)", mfcc13, "euclidean", "mean"),
        ("Exp1: Drop c0 & Liftering", "MFCC-12 (no c0)", mfcc12, "euclidean", "mean"),
        ("Exp1: Drop c0 & Liftering", "MFCC-12 (no c0) + Lifter(L=22)", mfcc12_lift, "euclidean", "mean"),
        ("Exp2: PLP-13 vs MFCC-13", "PLP-13", plp13, "euclidean", "mean"),
        ("Exp2: PLP-13 vs MFCC-13", "PLP-12 (no c0) + Lifter(L=22)", plp12_lift, "euclidean", "mean"),
        ("Exp3: Spherical, Mahal & Voting", "MFCC-13", mfcc13, "euclidean", "majority_vote"),
        ("Exp3: Spherical, Mahal & Voting", "MFCC-13", mfcc13, "spherical_cosine", "mean"),
        ("Exp3: Spherical, Mahal & Voting", "MFCC-13", mfcc13, "spherical_cosine", "majority_vote"),
        ("Exp3: Spherical, Mahal & Voting", "MFCC-13", mfcc13, "mahalanobis", "mean"),
        ("Exp3: Spherical, Mahal & Voting", "MFCC-13", mfcc13, "mahalanobis", "majority_vote"),
    ]

    all_rows: list[dict[str, object]] = []
    for exp_name, feat_label, extractor, dist_mode, eval_mode in runs:
        all_rows.extend(
            evaluate_frame_feature_kmeans(
                train_samples=train_samples,
                test_samples=test_samples,
                frame_extractor=extractor,
                experiment_name=exp_name,
                feature_label=feat_label,
                k_values=k_values,
                distance_mode=dist_mode,
                evaluation_mode=eval_mode,
            )
        )

    save_summary_table(all_rows, output_dir / "ablation_bt2.csv")
    for row in all_rows:
        print(
            f"  {row['Experiment']:30s} | {row['Feature']:30s} | "
            f"{row['Clustering / Distance']:34s} | {row['Evaluation']:21s} | K={row['K']} | "
            f"{row['Correct']}/{row['Total']} ({row['Accuracy (%)']:.2f}%)"
        )
    print(f"[BT2-Ext] Saved ablation_bt2.csv to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
