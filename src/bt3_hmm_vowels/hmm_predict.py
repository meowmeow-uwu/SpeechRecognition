"""Evaluate trained BT3 5-vowel HMM models on a Test directory.

Loads ``models/bt3/model_{a,e,i,o,u}.pkl`` and ``bt3_metadata.json``, evaluates
every WAV file under ``--test_dir``, logs per-file True/False predictions,
draws the 5x5 Confusion Matrix with best/worst highlights, and renders
5 decoded Viterbi state paths.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.bt3_hmm_vowels.hmm_models import decode_viterbi_winner, score_utterance
from src.bt3_hmm_vowels.hmm_train import extract_bt3_features
from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.metrics import compute_classification_metrics, evaluate_predictions
from src.core.plotting import plot_confusion_matrix, plot_viterbi_samples


def load_bt3_models(model_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load persisted BT3 vowel HMM models and training metadata."""
    meta_path = model_dir / "bt3_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"BT3 metadata not found: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    models = {vowel: joblib.load(model_dir / f"model_{vowel}.pkl") for vowel in VOWELS}
    return models, metadata


def select_viterbi_samples(
    samples: list[VowelSample],
    feats: list[np.ndarray],
    models: dict[str, Any],
    seed: int = 42,
    max_samples: int = 5,
) -> list[dict[str, Any]]:
    """Select one deterministic sample per vowel (up to 5) and decode Viterbi path."""
    rng = np.random.default_rng(seed)
    by_vowel: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        by_vowel.setdefault(sample.vowel, []).append(idx)

    chosen: list[int] = []
    for vowel in VOWELS:
        pool = by_vowel.get(vowel, [])
        if pool and len(chosen) < max_samples:
            chosen.append(int(pool[int(rng.integers(len(pool)))]))

    viterbi_items: list[dict[str, Any]] = []
    for idx in chosen:
        sample = samples[idx]
        x = feats[idx]
        decoded = decode_viterbi_winner(models, VOWELS, x)
        energy = np.linalg.norm(x[:, : min(13, x.shape[1])], axis=1)
        viterbi_items.append(
            {
                "file": f"{sample.speaker_id}/{sample.filepath.name}",
                "speaker": sample.speaker_id,
                "truth": sample.vowel,
                "prediction": decoded["prediction"],
                "logprob": decoded["logprob"],
                "n_frames": len(decoded["states"]),
                "n_states": decoded["n_states"],
                "states": decoded["states"],
                "energy": energy.tolist(),
            }
        )
    return viterbi_items


def evaluate_bt3_directory(
    test_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run BT3 inference + evaluation on ``test_dir`` and save all required artifacts."""
    t0 = time.perf_counter()
    models, metadata = load_bt3_models(model_dir)
    n_mfcc = int(metadata["n_mfcc"])
    seed = int(metadata.get("seed", 42))

    samples = load_vowel_dataset(test_dir, target_sr=16000)
    if not samples:
        raise ValueError(f"No WAV files found under {test_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    feats: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    for sample in samples:
        x = extract_bt3_features(sample, n_mfcc=n_mfcc)
        feats.append(x)
        sc = score_utterance(models, VOWELS, x)
        order = np.argsort(-sc, kind="stable")
        pred_vowel = VOWELS[int(order[0])]
        second_vowel = VOWELS[int(order[1])]
        true_idx = VOWELS.index(sample.vowel)
        margin = float(sc[true_idx] - np.delete(sc, true_idx).max())
        records.append(
            {
                "file": f"{sample.speaker_id}/{sample.filepath.name}",
                "speaker": sample.speaker_id,
                "true": sample.vowel,
                "pred": pred_vowel,
                "second": second_vowel,
                "margin": round(margin, 4),
            }
        )

    acc_pct, cm = evaluate_predictions(
        records,
        labels=VOWELS,
        save_csv_path=output_dir / "predictions_bt3_test.csv",
    )
    stats = compute_classification_metrics(records, labels=VOWELS)

    np.savetxt(
        output_dir / "confusion_matrix_5x5.csv",
        cm,
        fmt="%d",
        delimiter=",",
        header=",".join(VOWELS),
        comments="",
    )

    plot_confusion_matrix(
        cm=cm,
        labels=[f"/{v}/" for v in VOWELS],
        title=(
            f"Ma trận Nhầm lẫn BT3 — HMM Nguyên âm "
            f"(MFCC-{n_mfcc}, S={metadata['n_states']}, M={metadata['n_mixes']}, Acc = {acc_pct:.2f}%)"
        ),
        save_path=output_dir / "cm_bt3_test.png",
        highlight=True,
    )

    viterbi_items = select_viterbi_samples(samples, feats, models, seed=seed, max_samples=5)
    plot_viterbi_samples(
        samples_info=viterbi_items,
        title=f"Giải mã chuỗi trạng thái Viterbi — 5 mẫu kiểm thử BT3 (S={metadata['n_states']})",
        save_path=output_dir / "viterbi_5_samples.png",
    )
    viterbi_json = [{k: v for k, v in item.items() if k != "energy"} for item in viterbi_items]
    (output_dir / "viterbi_5_samples.json").write_text(
        json.dumps(viterbi_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "task": "BT3",
        "test_exposure": "LOCKED_1SHOT_INTEGRATED_007A",
        "test_dir": str(test_dir.as_posix()),
        "model_dir": str(model_dir.as_posix()),
        "config": {
            "n_mfcc": n_mfcc,
            "n_states": int(metadata["n_states"]),
            "n_mixes": int(metadata["n_mixes"]),
            "cmvn": metadata.get("cmvn", "none"),
            "seed": seed,
        },
        **stats,
        "runtime_sec": round(elapsed, 4),
        "ms_per_file": round(1000.0 * elapsed / len(samples), 2),
    }
    (output_dir / "test_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained BT3 5-vowel HMM models.")
    parser.add_argument("--test_dir", type=Path, default=Path("data/NguyenAmKiemThu-16k"))
    parser.add_argument("--model_dir", type=Path, default=Path("models/bt3"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/bt3"))
    args = parser.parse_args()

    summary = evaluate_bt3_directory(
        test_dir=args.test_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
    )
    print(
        f"[BT3 Test] {summary['n_correct']}/{summary['n_total']} "
        f"({summary['accuracy_pct']:.2f}%) | Macro-F1 = {summary['macro_f1_pct']:.2f}% | "
        f"Worst speaker = {summary['worst_speaker_acc_pct']:.2f}% | "
        f"Time = {summary['runtime_sec']:.2f}s ({summary['ms_per_file']:.1f} ms/file)"
    )


if __name__ == "__main__":
    main()
