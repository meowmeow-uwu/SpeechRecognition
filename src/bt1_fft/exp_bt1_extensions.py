"""BT1 extensions: MVDR spectral estimation (Murthi & Rao, 2000) evaluation."""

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
) -> np.ndarray:
    """Extract an L2-normalized average MVDR magnitude envelope over stable frames."""
    frames = frame_signal(y_stable, sr=sr, frame_ms=25.0, hop_ms=10.0)
    spectra = np.array(
        [np.sqrt(compute_mvdr_frame_power(fr, order=order, n_fft=n_fft)) for fr in frames],
        dtype=np.float64,
    )
    vec = np.mean(spectra, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


def _euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def evaluate_spectral_method(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    extractor: Callable[[VowelSample], np.ndarray],
    method_name: str,
    metric_name: str = "Euclidean",
    dist_fn: Callable[[np.ndarray, np.ndarray], float] = _euclidean_distance,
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
    """Run MVDR spectral estimation ablation (p in {12, 16}) vs FFT baseline."""
    n_fft = 512
    output_dir = Path("outputs/bt1")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset("data/NguyenAmHuanLuyen-16k", target_sr=16000)
    test_samples = load_vowel_dataset("data/NguyenAmKiemThu-16k", target_sr=16000)

    def _fft_ext(sample: VowelSample) -> np.ndarray:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        return extract_fft_vector(get_stable_region(y_act), sr=sample.sr, n_fft=n_fft)

    def _mvdr_ext(order: int) -> Callable[[VowelSample], np.ndarray]:
        def _extract(sample: VowelSample) -> np.ndarray:
            y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
            return extract_mvdr_vector(
                get_stable_region(y_act), sr=sample.sr, order=order, n_fft=n_fft
            )

        return _extract

    fft_row, fft_protos = evaluate_spectral_method(
        train_samples, test_samples, _fft_ext, f"FFT (N_FFT={n_fft})"
    )
    mvdr12_row, mvdr12_protos = evaluate_spectral_method(
        train_samples, test_samples, _mvdr_ext(12), f"MVDR (p=12, N_FFT={n_fft})"
    )
    mvdr16_row, mvdr16_protos = evaluate_spectral_method(
        train_samples, test_samples, _mvdr_ext(16), f"MVDR (p=16, N_FFT={n_fft})"
    )

    rows = [fft_row, mvdr12_row, mvdr16_row]
    save_summary_table(rows, output_dir / "ablation_bt1.csv")

    for row in rows:
        print(
            f"  {row['Feature']:26s} | {row['Distance Metric']:10s}: "
            f"{row['Correct']}/{row['Total']} ({row['Accuracy (%)']:.2f}%)"
        )

    best_mvdr_order, best_mvdr_protos = (
        (16, mvdr16_protos)
        if float(mvdr16_row["Accuracy (%)"]) >= float(mvdr12_row["Accuracy (%)"])
        else (12, mvdr12_protos)
    )
    plot_fft_vs_mvdr(
        fft_protos=fft_protos,
        mvdr_protos=best_mvdr_protos,
        sr=16000,
        n_fft=n_fft,
        mvdr_order=best_mvdr_order,
        save_path=output_dir / "fft_vs_mvdr.png",
    )
    print(f"[BT1-Ext] Saved fft_vs_mvdr.png and ablation_bt1.csv to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
