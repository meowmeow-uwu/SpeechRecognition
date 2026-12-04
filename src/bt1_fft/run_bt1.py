"""Run BT1 experiment: 5-vowel recognition using FFT vectors and Euclidean distance."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.features import extract_fft_vector
from src.core.vad import extract_speech_segment, get_stable_region

try:
    from src.core.metrics import evaluate_predictions, save_summary_table
except ImportError:

    def evaluate_predictions(
        records: list[dict],
        labels: list[str],
        save_csv_path: str | Path | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute accuracy (%) and confusion matrix, optionally saving CSV log."""
        enriched = []
        correct = 0
        label_to_idx = {label: idx for idx, label in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), dtype=int)

        for rec in records:
            is_correct = rec["true"] == rec["pred"]
            if is_correct:
                correct += 1
            row = dict(rec)
            row["result"] = "Đúng" if is_correct else "Sai"
            enriched.append(row)
            cm[label_to_idx[rec["true"]], label_to_idx[rec["pred"]]] += 1

        if save_csv_path is not None:
            out_path = Path(save_csv_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(enriched).to_csv(out_path, index=False, encoding="utf-8-sig")

        accuracy = (correct / len(records) * 100.0) if records else 0.0
        return accuracy, cm

    def save_summary_table(rows: list[dict], save_csv_path: str | Path) -> None:
        """Save experiment summary rows to a UTF-8-SIG CSV file."""
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")


try:
    from src.core.plotting import plot_confusion_matrix, plot_vowel_vectors
except ImportError:

    def plot_vowel_vectors(
        vectors_dict: dict[str, np.ndarray],
        title: str,
        xlabel: str,
        ylabel: str,
        save_path: str | Path,
    ) -> None:
        """Plot 5 vowel feature vectors on a single coordinate axis."""
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        for label, vec in vectors_dict.items():
            ax.plot(np.arange(len(vec)), vec, linewidth=1.6, label=label)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, which="major", linestyle="-", alpha=0.35)
        ax.minorticks_on()
        ax.grid(True, which="minor", linestyle=":", alpha=0.2)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)

    def plot_confusion_matrix(
        cm: np.ndarray,
        labels: list[str],
        title: str,
        save_path: str | Path,
        highlight: bool = True,
    ) -> None:
        """Plot confusion matrix with top X-axis and optional max correct/error highlight."""
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        n_classes = len(labels)
        fig_size = (max(6.5, n_classes * 0.45), max(5.8, n_classes * 0.42))
        fig, ax = plt.subplots(figsize=fig_size, dpi=300)

        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=22)

        ticks = np.arange(n_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        rot = 45 if n_classes > 10 else 0
        ha = "left" if n_classes > 10 else "center"
        ax.set_xticklabels(labels, rotation=rot, ha=ha, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)

        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Nhãn dự đoán", fontsize=10, labelpad=10)
        ax.set_ylabel("Nhãn thực tế", fontsize=10, labelpad=10)

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(n_classes):
            for j in range(n_classes):
                val = int(cm[i, j])
                color = "white" if val > thresh else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)

        legend_handles = []
        if highlight and n_classes > 0:
            diag_vals = np.diag(cm)
            max_diag = int(np.max(diag_vals))
            for idx in range(n_classes):
                if cm[idx, idx] == max_diag:
                    rect = patches.Rectangle(
                        (idx - 0.5, idx - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#16a34a",
                        linewidth=2.8,
                    )
                    ax.add_patch(rect)
            legend_handles.append(
                patches.Patch(
                    edgecolor="#16a34a",
                    facecolor="none",
                    linewidth=2.2,
                    label=f"Đúng nhiều nhất: {max_diag}",
                )
            )

            off_diag = cm.astype(float).copy()
            np.fill_diagonal(off_diag, -1.0)
            max_err = int(np.max(off_diag))
            if max_err > 0:
                err_rows, err_cols = np.where(off_diag == max_err)
                for r, c in zip(err_rows, err_cols):
                    rect = patches.Rectangle(
                        (c - 0.5, r - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#dc2626",
                        linewidth=2.8,
                    )
                    ax.add_patch(rect)
                legend_handles.append(
                    patches.Patch(
                        edgecolor="#dc2626",
                        facecolor="none",
                        linewidth=2.2,
                        label=f"Sai nhiều nhất: {max_err}",
                    )
                )

        if legend_handles:
            ax.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.06),
                ncol=len(legend_handles),
                frameon=True,
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def _extract_stable_fft(sample: VowelSample, n_fft: int) -> np.ndarray:
    """Run VAD -> middle-third stable region -> L2-normalized FFT vector."""
    y_active, _ = extract_speech_segment(sample.signal, sr=sample.sr)
    y_stable = get_stable_region(y_active)
    return extract_fft_vector(y_stable, sr=sample.sr, n_fft=n_fft)


def build_vowel_prototypes(
    train_samples: list[VowelSample],
    n_fft: int,
) -> dict[str, np.ndarray]:
    """Compute one average FFT prototype vector per vowel across training speakers."""
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in train_samples:
        grouped[sample.vowel].append(_extract_stable_fft(sample, n_fft=n_fft))

    return {
        vowel: np.mean(grouped[vowel], axis=0)
        for vowel in VOWELS
        if grouped[vowel]
    }


def evaluate_fft_config(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    n_fft: int,
    output_dir: Path,
) -> dict[str, object]:
    """Train prototypes and evaluate Euclidean nearest-prototype matching for one N_FFT."""
    prototypes = build_vowel_prototypes(train_samples, n_fft=n_fft)
    labels = list(VOWELS)

    records: list[dict] = []
    for sample in test_samples:
        test_vec = _extract_stable_fft(sample, n_fft=n_fft)
        pred_vowel = min(
            labels,
            key=lambda v: float(np.linalg.norm(test_vec - prototypes[v])),
        )
        records.append(
            {
                "file": sample.filepath.name,
                "speaker": sample.speaker_id,
                "true": sample.vowel,
                "pred": pred_vowel,
            }
        )

    pred_csv = output_dir / f"predictions_nfft_{n_fft}.csv"
    accuracy, cm = evaluate_predictions(records, labels=labels, save_csv_path=pred_csv)
    correct_count = sum(1 for r in records if r["true"] == r["pred"])

    return {
        "n_fft": n_fft,
        "correct": correct_count,
        "total": len(records),
        "accuracy": accuracy,
        "cm": cm,
        "prototypes": prototypes,
        "pred_csv": pred_csv,
    }


def main() -> None:
    """Run BT1 across N_FFT in {512, 1024, 2048} and save CSVs and plots."""
    train_dir = Path("data/NguyenAmHuanLuyen-16k")
    test_dir = Path("data/NguyenAmKiemThu-16k")
    output_dir = Path("outputs/bt1")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset(train_dir, target_sr=16000)
    test_samples = load_vowel_dataset(test_dir, target_sr=16000)

    n_train_speakers = len({s.speaker_id for s in train_samples})
    n_test_speakers = len({s.speaker_id for s in test_samples})
    print(
        f"[BT1] Train: {n_train_speakers} speakers / {len(train_samples)} files | "
        f"Test: {n_test_speakers} speakers / {len(test_samples)} files"
    )

    n_fft_values = [512, 1024, 2048]
    results = [
        evaluate_fft_config(train_samples, test_samples, n_fft=n_fft, output_dir=output_dir)
        for n_fft in n_fft_values
    ]

    summary_rows = [
        {
            "N_FFT": res["n_fft"],
            "Correct": res["correct"],
            "Total": res["total"],
            "Accuracy (%)": round(float(res["accuracy"]), 2),
        }
        for res in results
    ]
    save_summary_table(summary_rows, output_dir / "summary_bt1.csv")

    for row in summary_rows:
        print(
            f"  N_FFT={row['N_FFT']:4d}: {row['Correct']}/{row['Total']} "
            f"({row['Accuracy (%)']:.2f}%)"
        )

    best_res = max(results, key=lambda r: float(r["accuracy"]))
    best_n_fft = int(best_res["n_fft"])
    best_acc = float(best_res["accuracy"])
    print(f"[BT1] Best N_FFT={best_n_fft} with Accuracy={best_acc:.2f}%")

    vectors_for_plot = {
        f"/{vowel}/": best_res["prototypes"][vowel]
        for vowel in VOWELS
    }
    plot_vowel_vectors(
        vectors_dict=vectors_for_plot,
        title=f"5 Vector Đặc trưng Phổ FFT Trung bình (N_FFT = {best_n_fft})",
        xlabel="Chỉ số bin tần số (k)",
        ylabel="Biên độ phổ chuẩn hóa L2",
        save_path=output_dir / "vectors_fft_best.png",
    )

    plot_confusion_matrix(
        cm=best_res["cm"],
        labels=[f"/{v}/" for v in VOWELS],
        title=f"Ma trận Nhầm lẫn BT1 — FFT (N_FFT = {best_n_fft}, Acc = {best_acc:.2f}%)",
        save_path=output_dir / "cm_bt1_best.png",
        highlight=True,
    )
    print(f"[BT1] Saved outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
