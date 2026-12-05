"""Run BT2 experiment: MFCC-13 Baseline (K=1) and K-Means (K=2..5) vowel recognition."""

from __future__ import annotations

from pathlib import Path

from src.bt2_mfcc_kmeans.kmeans_matcher import KMeansVowelMatcher
from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset

try:
    from src.core.metrics import evaluate_predictions, save_summary_table
except ImportError:
    from src.bt1_fft.run_bt1 import evaluate_predictions, save_summary_table

try:
    from src.core.plotting import plot_confusion_matrix, plot_vowel_vectors
except ImportError:
    from src.bt1_fft.run_bt1 import plot_confusion_matrix, plot_vowel_vectors


def evaluate_k_config(
    train_samples: list[VowelSample],
    test_samples: list[VowelSample],
    k: int,
    output_dir: Path,
) -> dict[str, object]:
    """Fit KMeansVowelMatcher(k) and evaluate on all test vowel samples."""
    matcher = KMeansVowelMatcher(k=k, n_mfcc=13, sr=16000, random_state=42, n_init=10)
    matcher.fit(train_samples)

    labels = list(VOWELS)
    records = [
        {
            "file": sample.filepath.name,
            "speaker": sample.speaker_id,
            "true": sample.vowel,
            "pred": matcher.predict_sample(sample),
        }
        for sample in test_samples
    ]

    pred_csv = output_dir / f"predictions_k_{k}.csv"
    accuracy, cm = evaluate_predictions(records, labels=labels, save_csv_path=pred_csv)
    correct_count = sum(1 for r in records if r["true"] == r["pred"])

    return {
        "k": k,
        "matcher": matcher,
        "correct": correct_count,
        "total": len(records),
        "accuracy": accuracy,
        "cm": cm,
        "pred_csv": pred_csv,
    }


def main() -> None:
    """Run BT2 across K in {1, 2, 3, 4, 5} and save CSV tables and figures."""
    train_dir = Path("data/NguyenAmHuanLuyen-16k")
    test_dir = Path("data/NguyenAmKiemThu-16k")
    output_dir = Path("outputs/bt2")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_vowel_dataset(train_dir, target_sr=16000)
    test_samples = load_vowel_dataset(test_dir, target_sr=16000)

    n_train_speakers = len({s.speaker_id for s in train_samples})
    n_test_speakers = len({s.speaker_id for s in test_samples})
    print(
        f"[BT2] Train: {n_train_speakers} speakers / {len(train_samples)} files | "
        f"Test: {n_test_speakers} speakers / {len(test_samples)} files"
    )

    k_values = [1, 2, 3, 4, 5]
    results = [
        evaluate_k_config(train_samples, test_samples, k=k, output_dir=output_dir)
        for k in k_values
    ]

    summary_rows = [
        {
            "K": res["k"],
            "Mode": "Baseline (Mean)" if res["k"] == 1 else f"K-Means (K={res['k']})",
            "Correct": res["correct"],
            "Total": res["total"],
            "Accuracy (%)": round(float(res["accuracy"]), 2),
        }
        for res in results
    ]
    save_summary_table(summary_rows, output_dir / "summary_bt2.csv")

    for row in summary_rows:
        print(
            f"  K={row['K']} ({row['Mode']:15s}): {row['Correct']}/{row['Total']} "
            f"({row['Accuracy (%)']:.2f}%)"
        )

    baseline_res = results[0]
    baseline_matcher: KMeansVowelMatcher = baseline_res["matcher"]  # type: ignore[assignment]
    baseline_vectors = {
        f"/{vowel}/": vec
        for vowel, vec in baseline_matcher.get_single_prototypes().items()
    }
    plot_vowel_vectors(
        vectors_dict=baseline_vectors,
        title="5 Vector Đặc trưng MFCC-13 Baseline (K = 1)",
        xlabel="Chỉ số hệ số MFCC (0 – 12)",
        ylabel="Giá trị hệ số MFCC trung bình",
        save_path=output_dir / "vectors_mfcc_baseline.png",
    )

    best_res = max(results, key=lambda r: float(r["accuracy"]))
    best_k = int(best_res["k"])
    best_acc = float(best_res["accuracy"])
    print(f"[BT2] Best K={best_k} with Accuracy={best_acc:.2f}%")

    plot_confusion_matrix(
        cm=best_res["cm"],
        labels=[f"/{v}/" for v in VOWELS],
        title=f"Ma trận Nhầm lẫn BT2 — MFCC-13 + K-Means (K = {best_k}, Acc = {best_acc:.2f}%)",
        save_path=output_dir / "cm_bt2_best.png",
        highlight=True,
    )
    print(f"[BT2] Saved outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
