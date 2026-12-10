"""Live exam CLI inference & evaluation for BT4 52-word HMM models.

Supports:
  - Nested speaker folders (<Spk>/<Spk>01.wav, <Spk>/<Spk>_VC01.wav)
  - Flat WAV directory (*.wav) with or without external --labels_csv (file,label)
  - Fast single-bundle loading (models/bt4/bt4_bundle.joblib) with per-file .pkl fallback
  - Exports predictions_bt4.csv, runtime_report.json, viterbi_5_samples.png/.json,
    and 52x52 Confusion Matrix CSV + PNG when ground-truth labels are present.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

from src.bt4_hmm_words.dataset_words import WORD_CODES, WordSample, load_bt4_dataset
from src.bt4_hmm_words.features_bt4 import extract_bt4_mfcc39
from src.bt4_hmm_words.hmm_models import decode_viterbi_winner, score_utterance

try:
    from src.core.plotting import plot_confusion_matrix, plot_viterbi_samples
except ImportError:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot_confusion_matrix(
        cm: np.ndarray,
        labels: list[str],
        title: str,
        save_path: str | Path,
        highlight: bool = True,
    ) -> None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(labels)
        fig, ax = plt.subplots(figsize=(13.5, 12.0), dpi=200)
        fig.patch.set_facecolor("white")
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=10, labelpad=10)
        ax.set_ylabel("Nhãn thực tế (True)", fontsize=10, labelpad=10)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=20)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    def plot_viterbi_samples(
        samples_info: list[dict[str, Any]],
        title: str,
        save_path: str | Path,
    ) -> None:
        if not samples_info:
            return
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        k = len(samples_info)
        fig, axes = plt.subplots(k, 1, figsize=(10.5, max(3.2, 2.35 * k)), dpi=180)
        fig.patch.set_facecolor("white")
        axes_arr = np.atleast_1d(axes)
        for ax, item in zip(axes_arr, samples_info):
            states = np.asarray(item["states"], dtype=int)
            n_states = int(item["n_states"])
            frames = np.arange(states.size)
            energy = item.get("energy")
            if energy is not None and len(energy) == states.size:
                env = np.asarray(energy, dtype=np.float64)
                span = float(env.max() - env.min())
                env_scaled = (env - env.min()) / max(span, 1e-12) * max(1, n_states - 1)
                ax.fill_between(frames, 0, env_scaled, color="#cbd5e1", alpha=0.55)
            ax.step(frames, states, where="mid", color="#2563eb", linewidth=2.0)
            ax.set_ylim(-0.35, max(0.35, n_states - 0.65))
            ax.set_yticks(list(range(n_states)))
            ax.set_ylabel("Trạng thái", fontsize=9)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            truth = str(item.get("truth", "") or "?")
            pred = str(item.get("prediction", ""))
            ax.set_title(f"{item['file']} | Thực tế: {truth} | Dự đoán: {pred} | logP={item['logprob']:.1f}", fontsize=9.5)
        axes_arr[-1].set_xlabel("Chỉ số khung (Frame index)", fontsize=10)
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        fig.savefig(out_path, dpi=180, facecolor="white")
        plt.close(fig)


def load_bt4_models(model_dir: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Load BT4 52-word models from bundle.joblib or individual model_VC*.pkl files."""
    bundle_path = model_dir / "bt4_bundle.joblib"
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        return bundle["models"], bundle.get("word_names", {}), bundle.get("metadata", {})

    meta_path = model_dir / "bt4_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    models = {code: joblib.load(model_dir / f"model_{code}.pkl") for code in WORD_CODES}
    return models, metadata.get("word_names", {}), metadata


def predict_bt4_directory(
    test_dir: Path,
    model_dir: Path,
    output_dir: Path,
    labels_csv: Path | None = None,
) -> dict[str, Any]:
    """Run BT4 inference on any WAV directory (nested or flat) and save full outputs."""
    t0 = time.perf_counter()
    models, word_names, metadata = load_bt4_models(model_dir)
    seed = int(metadata.get("seed", 42))

    samples, parsed_names = load_bt4_dataset(
        root_dir=test_dir,
        target_sr=16000,
        labels_csv=labels_csv,
        require_labels=False,
    )
    effective_names = {**parsed_names, **word_names}

    output_dir.mkdir(parents=True, exist_ok=True)
    feats: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    for sample in samples:
        x = extract_bt4_mfcc39(sample.signal, sr=sample.sr, speed=1.0, apply_utt_cmn=True)
        feats.append(x)
        sc = score_utterance(models, WORD_CODES, x)
        order = np.argsort(-sc, kind="stable")
        pred_code = WORD_CODES[int(order[0])]
        second_code = WORD_CODES[int(order[1])]
        truth = sample.word_code
        margin = None
        result = ""
        if truth:
            true_idx = WORD_CODES.index(truth)
            margin = round(float(sc[true_idx] - np.delete(sc, true_idx).max()), 4)
            result = "Đúng" if truth == pred_code else "Sai"

        records.append(
            {
                "file": sample.rel_path,
                "speaker": sample.speaker_id,
                "true": truth,
                "true_word": effective_names.get(truth, ""),
                "pred": pred_code,
                "pred_word": effective_names.get(pred_code, ""),
                "second": second_code,
                "top1_loglik": round(float(sc[int(order[0])]), 3),
                "margin": margin if margin is not None else "",
                "result": result,
            }
        )

    _save_csv(records, output_dir / "predictions_bt4.csv")

    # Deterministic Viterbi 5-sample visualization
    rng = np.random.default_rng(seed)
    k = min(5, len(samples))
    chosen = sorted(int(i) for i in rng.choice(len(samples), size=k, replace=False))
    viterbi_items: list[dict[str, Any]] = []
    for idx in chosen:
        sample = samples[idx]
        x = feats[idx]
        decoded = decode_viterbi_winner(models, WORD_CODES, x)
        energy = np.linalg.norm(x[:, :13], axis=1)
        pred_lbl = decoded["prediction"]
        pred_disp = f"{pred_lbl} ({effective_names[pred_lbl]})" if pred_lbl in effective_names else pred_lbl
        truth_lbl = sample.word_code
        truth_disp = f"{truth_lbl} ({effective_names[truth_lbl]})" if truth_lbl in effective_names else truth_lbl
        viterbi_items.append(
            {
                "file": sample.rel_path,
                "speaker": sample.speaker_id,
                "truth": truth_disp,
                "prediction": pred_disp,
                "truth_code": truth_lbl,
                "prediction_code": pred_lbl,
                "logprob": decoded["logprob"],
                "n_frames": len(decoded["states"]),
                "n_states": decoded["n_states"],
                "states": decoded["states"],
                "energy": energy.tolist(),
            }
        )

    plot_viterbi_samples(
        samples_info=viterbi_items,
        title=f"Giải mã chuỗi trạng thái Viterbi — 5 mẫu kiểm thử BT4 (S={metadata.get('n_states', 4)})",
        save_path=output_dir / "viterbi_5_samples.png",
    )
    viterbi_json = [{kk: vv for kk, vv in item.items() if kk != "energy"} for item in viterbi_items]
    (output_dir / "viterbi_5_samples.json").write_text(
        json.dumps(viterbi_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    labeled = [r for r in records if r["true"]]
    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "task": "BT4",
        "model_tag": metadata.get("selected_tag", "BEST_QUAN_LOCKED_CV"),
        "test_dir": str(test_dir.as_posix()),
        "n_files": len(records),
        "n_labeled": len(labeled),
        "runtime_sec": round(elapsed, 4),
        "ms_per_file": round(1000.0 * elapsed / max(1, len(records)), 2),
    }

    if labeled:
        y_true = [r["true"] for r in labeled]
        y_pred = [r["pred"] for r in labeled]
        cm = confusion_matrix(y_true, y_pred, labels=list(WORD_CODES))
        acc_pct = float(np.trace(cm) / cm.sum() * 100.0)
        macro_f1 = float(f1_score(y_true, y_pred, labels=list(WORD_CODES), average="macro", zero_division=0) * 100.0)
        report["n_correct"] = int(np.trace(cm))
        report["accuracy_pct"] = round(acc_pct, 2)
        report["macro_f1_pct"] = round(macro_f1, 2)

        np.savetxt(
            output_dir / "confusion_matrix_52x52.csv",
            cm,
            fmt="%d",
            delimiter=",",
            header=",".join(WORD_CODES),
            comments="",
        )
        plot_confusion_matrix(
            cm=cm,
            labels=list(WORD_CODES),
            title=f"Ma trận Nhầm lẫn 52x52 — BT4 HMM Từ lệnh (Acc = {acc_pct:.2f}%)",
            save_path=output_dir / "cm_bt4_test_52x52.png",
            highlight=True,
        )

    (output_dir / "runtime_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BT4 52-word HMM inference on exam/test directory.")
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, default=Path("models/bt4"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/bt4_pred"))
    parser.add_argument("--labels_csv", type=Path, default=None)
    args = parser.parse_args()

    report = predict_bt4_directory(
        test_dir=args.test_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        labels_csv=args.labels_csv,
    )
    acc_part = (
        f" | Labeled Acc = {report['n_correct']}/{report['n_labeled']} ({report['accuracy_pct']:.2f}%)"
        if report["n_labeled"] > 0
        else " | Unlabeled exam mode"
    )
    print(
        f"[BT4 Predict] {report['n_files']} WAVs in {report['runtime_sec']:.2f}s "
        f"({report['ms_per_file']:.1f} ms/file){acc_part}",
        flush=True,
    )


if __name__ == "__main__":
    main()
