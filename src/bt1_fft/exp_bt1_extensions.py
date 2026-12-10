"""BT1 extensions: MVDR spectral estimation and distance metric ablation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import inv, toeplitz

from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.features import extract_fft_vector
from src.core.vad import extract_speech_segment, frame_signal, get_stable_region

try:
    from src.core.metrics import evaluate_predictions, save_summary_table
except ImportError:
    from src.bt1_fft.run_bt1 import evaluate_predictions, save_summary_table


_VOWEL_COLORS = {
    "a": "#2563eb",
    "e": "#dc2626",
    "i": "#16a34a",
    "o": "#d97706",
    "u": "#7c3aed",
}


def compute_mvdr_frame_power(
    frame: np.ndarray,
    order: int = 12,
    n_fft: int = 512,
) -> np.ndarray:
    """Compute the Capon/MVDR power spectrum for a single speech frame."""
    win = np.hamming(frame.shape[0])
    x = frame * win
    n_samples = x.shape[0]

    autocorr = np.array(
        [np.dot(x[: n_samples - k], x[k:]) / n_samples for k in range(order + 1)],
        dtype=np.float64,
    )
    autocorr[0] = max(autocorr[0] * (1.0 + 1e-6), 1e-12)

    r_inv = inv(toeplitz(autocorr))

    # v^H(w) R^{-1} v(w) = sum_{k=-p}^{p} c_k e^{-j w k}, where c_k = sum_{n-m=k} (R^{-1})_{m,n}
    coeff_buf = np.zeros(n_fft, dtype=np.float64)
    coeff_buf[0] = np.trace(r_inv)
    for k in range(1, order + 1):
        diag_sum = float(np.trace(r_inv, offset=k))
        coeff_buf[k] = diag_sum
        coeff_buf[n_fft - k] = diag_sum

    denom = np.maximum(np.real(np.fft.fft(coeff_buf, n=n_fft)), 1e-12)
    return 1.0 / denom


def extract_mvdr_vector(
    y_stable: np.ndarray,
    sr: int = 16000,
    order: int = 12,
    n_fft: int = 512,
    power: bool = False,
    max_freq_hz: float | None = None,
) -> np.ndarray:
    """Extract normalized average MVDR magnitude or power spectrum over stable frames."""
    frames = frame_signal(y_stable, sr=sr, frame_ms=25.0, hop_ms=10.0)
    spectra = np.array(
        [compute_mvdr_frame_power(fr, order=order, n_fft=n_fft) for fr in frames],
        dtype=np.float64,
    )
    if not power:
        spectra = np.sqrt(spectra)

    if max_freq_hz is not None:
        cutoff_bin = int(round(max_freq_hz * n_fft / sr)) + 1
        spectra = spectra[:, :cutoff_bin]

    if power:
        spectra = spectra / np.maximum(np.sum(spectra, axis=1, keepdims=True), 1e-12)
        vec = np.mean(spectra, axis=0)
        return vec / np.maximum(float(np.sum(vec)), 1e-12)

    vec = np.mean(spectra, axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def extract_fft_power_vector(
    y_stable: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    max_freq_hz: float | None = None,
) -> np.ndarray:
    """Extract L1-normalized average FFT power spectrum |X[k]|^2 over stable frames."""
    frames = frame_signal(y_stable, sr=sr, frame_ms=25.0, hop_ms=10.0)
    win = np.hamming(frames.shape[1])
    power_frames = np.abs(np.fft.fft(frames * win[np.newaxis, :], n=n_fft, axis=1)) ** 2
    if max_freq_hz is not None:
        cutoff_bin = int(round(max_freq_hz * n_fft / sr)) + 1
        power_frames = power_frames[:, :cutoff_bin]
    power_frames = power_frames / np.maximum(
        np.sum(power_frames, axis=1, keepdims=True), 1e-12
    )
    vec = np.mean(power_frames, axis=0)
    return vec / np.maximum(float(np.sum(vec)), 1e-12)


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(1.0 - np.dot(a, b) / max(denom, 1e-12))


def manhattan_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)))


def itakura_saito_distance(p_test: np.ndarray, p_ref: np.ndarray) -> float:
    """Itakura-Saito divergence on power spectra: mean(P/Q - log(P/Q) - 1)."""
    pa = np.maximum(p_test, 1e-12)
    pb = np.maximum(p_ref, 1e-12)
    ratio = pa / pb
    return float(np.mean(ratio - np.log(ratio) - 1.0))


DISTANCE_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "Euclidean": euclidean_distance,
    "Cosine": cosine_distance,
    "Manhattan (L1)": manhattan_distance,
    "Itakura-Saito": itakura_saito_distance,
}


def build_sample_extractor(
    feature_key: str,
    n_fft: int,
    power: bool,
    max_freq_hz: float | None = None,
) -> Callable[[VowelSample], np.ndarray]:
    """Create a sample-to-vector extractor for FFT or MVDR configurations."""

    def _extract(sample: VowelSample) -> np.ndarray:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        if feature_key == "fft":
            if power:
                return extract_fft_power_vector(
                    y_stb, sr=sample.sr, n_fft=n_fft, max_freq_hz=max_freq_hz
                )
            vec = extract_fft_vector(y_stb, sr=sample.sr, n_fft=n_fft)
            if max_freq_hz is not None:
                cutoff_bin = int(round(max_freq_hz * n_fft / sample.sr)) + 1
                vec = vec[:cutoff_bin]
                norm = float(np.linalg.norm(vec))
                vec = vec / norm if norm > 1e-12 else vec
            return vec

        order = int(feature_key.split("_p")[1])
        return extract_mvdr_vector(
            y_stb,
            sr=sample.sr,
            order=order,
            n_fft=n_fft,
            power=power,
            max_freq_hz=max_freq_hz,
        )

    return _extract


def evaluate_spectral_method(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    extractor: Callable[[VowelSample], np.ndarray],
    method_name: str,
    band_label: str,
    metric_name: str,
    dist_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Build 5 vowel prototypes from train and evaluate matching on test."""
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in train_samples:
        grouped[sample.vowel].append(extractor(sample))

    prototypes = {vowel: np.mean(grouped[vowel], axis=0) for vowel in VOWELS}
    labels = list(VOWELS)

    records = []
    for sample in test_samples:
        test_vec = extractor(sample)
        pred_vowel = min(labels, key=lambda v: dist_fn(test_vec, prototypes[v]))
        records.append(
            {
                "file": sample.filepath.name,
                "speaker": sample.speaker_id,
                "true": sample.vowel,
                "pred": pred_vowel,
            }
        )

    accuracy, _ = evaluate_predictions(records, labels=labels, save_csv_path=None)
    correct_count = sum(1 for r in records if r["true"] == r["pred"])
    row = {
        "Feature": method_name,
        "Band": band_label,
        "Distance Metric": metric_name,
        "Correct": correct_count,
        "Total": len(records),
        "Accuracy (%)": round(float(accuracy), 2),
    }
    return row, prototypes


def plot_fft_vs_mvdr(
    fft_protos: dict[str, np.ndarray],
    mvdr_protos: dict[str, np.ndarray],
    sr: int,
    n_fft: int,
    mvdr_order: int,
    save_path: Path,
) -> None:
    """Plot 5-vowel FFT vs MVDR spectra on the physical 0-4000 Hz frequency axis."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = freqs <= 4000.0
    freq_axis = freqs[mask]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300, sharey=False)
    panels = [
        (axes[0], fft_protos, f"Phổ FFT Chuẩn (N_FFT = {n_fft})"),
        (axes[1], mvdr_protos, f"Đường bao Phổ MVDR (p = {mvdr_order}, N_FFT = {n_fft})"),
    ]

    for ax, protos, panel_title in panels:
        for vowel in VOWELS:
            spec = protos[vowel][: len(freqs)][mask]
            ax.plot(
                freq_axis,
                spec,
                linewidth=1.8,
                color=_VOWEL_COLORS[vowel],
                label=f"/{vowel}/",
            )
        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Tần số (Hz)", fontsize=10)
        ax.set_ylabel("Biên độ phổ chuẩn hóa L2", fontsize=10)
        ax.set_xlim(0, 4000)
        ax.grid(True, which="major", linestyle="-", alpha=0.35)
        ax.minorticks_on()
        ax.grid(True, which="minor", linestyle=":", alpha=0.2)
        ax.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "So sánh Phổ FFT và Đường bao Phổ Thích nghi MVDR (0 – 4000 Hz)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run MVDR and distance metric ablation experiments for BT1."""
    n_fft = 512
    output_dir = Path("outputs/bt1")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset("data/NguyenAmHuanLuyen-16k", target_sr=16000)
    test_samples = load_vowel_dataset("data/NguyenAmKiemThu-16k", target_sr=16000)

    feature_configs = [
        ("fft", f"FFT (N_FFT={n_fft})"),
        ("mvdr_p12", f"MVDR (p=12, N_FFT={n_fft})"),
        ("mvdr_p16", f"MVDR (p=16, N_FFT={n_fft})"),
    ]

    rows: list[dict[str, object]] = []
    saved_protos: dict[str, dict[str, np.ndarray]] = {}

    for feat_key, feat_label in feature_configs:
        for metric_name, dist_fn in DISTANCE_METRICS.items():
            use_power = metric_name == "Itakura-Saito"
            ext = build_sample_extractor(feat_key, n_fft=n_fft, power=use_power)
            row, protos = evaluate_spectral_method(
                train_samples=train_samples,
                test_samples=test_samples,
                extractor=ext,
                method_name=feat_label,
                band_label="0-8000 Hz (Full)",
                metric_name=metric_name,
                dist_fn=dist_fn,
            )
            rows.append(row)
            if metric_name == "Euclidean":
                saved_protos[feat_key] = protos

        # Also evaluate Itakura-Saito restricted to the 0-4000 Hz vowel formant band
        ext_4k = build_sample_extractor(
            feat_key, n_fft=n_fft, power=True, max_freq_hz=4000.0
        )
        row_4k, _ = evaluate_spectral_method(
            train_samples=train_samples,
            test_samples=test_samples,
            extractor=ext_4k,
            method_name=feat_label,
            band_label="0-4000 Hz (Formant)",
            metric_name="Itakura-Saito",
            dist_fn=itakura_saito_distance,
        )
        rows.append(row_4k)

    save_summary_table(rows, output_dir / "ablation_bt1.csv")

    for row in rows:
        print(
            f"  {row['Feature']:24s} | {row['Band']:19s} | {row['Distance Metric']:14s}: "
            f"{row['Correct']}/{row['Total']} ({row['Accuracy (%)']:.2f}%)"
        )

    mvdr16_acc = next(
        float(r["Accuracy (%)"])
        for r in rows
        if r["Feature"] == f"MVDR (p=16, N_FFT={n_fft})" and r["Distance Metric"] == "Euclidean"
    )
    mvdr12_acc = next(
        float(r["Accuracy (%)"])
        for r in rows
        if r["Feature"] == f"MVDR (p=12, N_FFT={n_fft})" and r["Distance Metric"] == "Euclidean"
    )
    best_order = 16 if mvdr16_acc >= mvdr12_acc else 12
    best_mvdr_key = f"mvdr_p{best_order}"

    plot_fft_vs_mvdr(
        fft_protos=saved_protos["fft"],
        mvdr_protos=saved_protos[best_mvdr_key],
        sr=16000,
        n_fft=n_fft,
        mvdr_order=best_order,
        save_path=output_dir / "fft_vs_mvdr.png",
    )
    print(f"[BT1-Ext] Saved complete ablation_bt1.csv and fft_vs_mvdr.png to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
