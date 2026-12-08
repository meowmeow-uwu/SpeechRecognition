"""Train BT4 52-word HMM models using Best Quan pipeline + 5-fold GroupKFold CV.

Locked configuration (Best Quan):
  - Feature pipeline: Var_B_STE VAD + per_frame DC + MFCC-39 (40 mel, width=5) + utt_cmn
  - Train-only augmentation: speed perturbation (0.9x, 1.1x)
  - Topology: Left-to-Right Bakis HMM (nStates=4, nMixes=1, diag covariance)
  - Validation: 5-fold speaker-disjoint GroupKFold on 20 Train speakers (A..T, 1,040 WAVs)
    reporting Overall CV, OLD_2017 (10 speakers), NEW_2024 (10 speakers), and Gap (pp)
  - Final retrain: 100% of 20 Train speakers (3,120 sequences with speed aug) ->
    saves models/bt4/model_VC01.pkl .. model_VC52.pkl + models/bt4/bt4_bundle.joblib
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
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

from src.bt4_hmm_words.dataset_words import (
    BT4_NEW_2024,
    BT4_OLD_2017,
    WORD_CODES,
    WordSample,
    load_bt4_dataset,
)
from src.bt4_hmm_words.features_bt4 import SPEED_FACTORS, extract_bt4_mfcc39
from src.bt4_hmm_words.hmm_models import SequenceGuardError, fit_bakis_hmm, score_utterance

try:
    from src.core.plotting import plot_confusion_matrix, plot_em_curves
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

    def plot_em_curves(
        histories: dict[str, list[float]],
        title: str,
        save_path: str | Path,
        max_legend: int = 10,
    ) -> None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
        fig.patch.set_facecolor("white")
        for vals in histories.values():
            if vals:
                ax.plot(np.arange(1, len(vals) + 1), vals, linewidth=1.0, alpha=0.55)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Vòng lặp EM (Iteration)", fontsize=10)
        ax.set_ylabel("Log-Likelihood trên tập huấn luyện", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, facecolor="white")
        plt.close(fig)


# Default 6 M=1 cells (~15-17 min); add --full_gmm_grid to include M=2,3 GMM cells
DEFAULT_CV_GRID_SPECS: list[tuple[int, int, bool]] = [
    (4, 1, False),
    (3, 1, True),
    (4, 1, True),
    (5, 1, True),
    (6, 1, True),
    (7, 1, True),
]
GMM_CV_GRID_SPECS: list[tuple[int, int, bool]] = [
    (3, 2, True),
    (4, 2, True),
    (5, 2, True),
    (3, 3, True),
    (4, 3, True),
    (5, 3, True),
]


def _fit_one_word(
    code: str,
    seqs: list[np.ndarray],
    n_states: int,
    n_mix: int,
    seed: int,
) -> tuple[str, Any]:
    with threadpool_limits(limits=1):
        model = fit_bakis_hmm(
            seqs,
            n_states=n_states,
            n_mix=n_mix,
            n_iter=100,
            tol=1e-4,
            min_covar=1e-3,
            seed=seed,
        )
    return code, model


def _summarize_oof(oof_records: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [r["true"] for r in oof_records]
    y_pred = [r["pred"] for r in oof_records]
    cm = confusion_matrix(y_true, y_pred, labels=list(WORD_CODES))
    overall = float(np.trace(cm) / cm.sum() * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(WORD_CODES), average="macro", zero_division=0) * 100.0)

    old_rows = [r for r in oof_records if r["speaker"] in BT4_OLD_2017]
    new_rows = [r for r in oof_records if r["speaker"] in BT4_NEW_2024]
    old_acc = float(np.mean([r["true"] == r["pred"] for r in old_rows]) * 100.0) if old_rows else 0.0
    new_acc = float(np.mean([r["true"] == r["pred"] for r in new_rows]) * 100.0) if new_rows else 0.0

    by_spk: dict[str, list[int]] = defaultdict(list)
    for r in oof_records:
        by_spk[r["speaker"]].append(int(r["true"] == r["pred"]))
    worst_spk_acc = float(min(np.mean(v) for v in by_spk.values()) * 100.0)

    return {
        "cm": cm,
        "accuracy_pct": round(overall, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "old_2017_pct": round(old_acc, 2),
        "new_2024_pct": round(new_acc, 2),
        "subgroup_gap_pp": round(old_acc - new_acc, 2),
        "worst_speaker_pct": round(worst_spk_acc, 2),
        "n_correct": int(np.trace(cm)),
        "n_total": int(cm.sum()),
        "by_speaker": {s: round(float(np.mean(v) * 100.0), 2) for s, v in sorted(by_spk.items())},
    }


def evaluate_bt4_cv(
    samples: list[WordSample],
    base_feats: list[np.ndarray],
    aug_feats: dict[float, list[np.ndarray]],
    n_states: int,
    n_mix: int,
    use_speed_aug: bool,
    seed: int = 42,
    workers: int = 3,
) -> dict[str, Any]:
    """Run 5-fold speaker-disjoint GroupKFold CV for one BT4 configuration."""
    groups = np.array([s.speaker_id for s in samples])
    y_labels = np.array([s.word_code for s in samples])
    splitter = GroupKFold(n_splits=5)

    oof_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(groups, y_labels, groups)):
        if set(groups[tr_idx]) & set(groups[va_idx]):
            raise RuntimeError(f"Speaker leakage detected in BT4 fold {fold_idx}.")

        by_word: dict[str, list[np.ndarray]] = defaultdict(list)
        for idx in tr_idx:
            code = samples[idx].word_code
            by_word[code].append(base_feats[idx])
            if use_speed_aug:
                for factor in SPEED_FACTORS:
                    by_word[code].append(aug_feats[factor][idx])

        try:
            if workers > 1:
                with parallel_config(backend="loky", inner_max_num_threads=1):
                    fitted = Parallel(n_jobs=min(workers, len(WORD_CODES)))(
                        delayed(_fit_one_word)(code, by_word[code], n_states, n_mix, seed)
                        for code in WORD_CODES
                    )
            else:
                fitted = [
                    _fit_one_word(code, by_word[code], n_states, n_mix, seed)
                    for code in WORD_CODES
                ]
        except (SequenceGuardError, ArithmeticError, ValueError) as exc:
            return {
                "status": "FAILED",
                "error": str(exc),
                "accuracy_pct": None,
                "macro_f1_pct": None,
                "old_2017_pct": None,
                "new_2024_pct": None,
                "subgroup_gap_pp": None,
                "worst_speaker_pct": None,
                "n_correct": 0,
                "n_total": len(samples),
                "runtime_sec": round(time.perf_counter() - t0, 2),
                "oof_records": [],
            }

        models = dict(fitted)
        for idx in va_idx:
            sample = samples[idx]
            sc = score_utterance(models, WORD_CODES, base_feats[idx])
            order = np.argsort(-sc, kind="stable")
            pred_code = WORD_CODES[int(order[0])]
            second_code = WORD_CODES[int(order[1])]
            true_idx = WORD_CODES.index(sample.word_code)
            margin = float(sc[true_idx] - np.delete(sc, true_idx).max())
            oof_records.append(
                {
                    "fold": fold_idx,
                    "file": sample.rel_path,
                    "speaker": sample.speaker_id,
                    "cohort": "OLD_2017" if sample.speaker_id in BT4_OLD_2017 else "NEW_2024",
                    "true": sample.word_code,
                    "word_name": sample.word_name,
                    "pred": pred_code,
                    "second": second_code,
                    "margin": round(margin, 4),
                    "result": "Đúng" if sample.word_code == pred_code else "Sai",
                }
            )

    summary = _summarize_oof(oof_records)
    summary["status"] = "EXECUTED"
    summary["error"] = ""
    summary["runtime_sec"] = round(time.perf_counter() - t0, 2)
    summary["oof_records"] = oof_records
    return summary


def train_final_bt4_models(
    samples: list[WordSample],
    word_names: dict[str, str],
    base_feats: list[np.ndarray],
    aug_feats: dict[float, list[np.ndarray]],
    n_states: int,
    n_mix: int,
    use_speed_aug: bool,
    model_dir: Path,
    output_dir: Path,
    seed: int = 42,
    workers: int = 3,
) -> dict[str, Any]:
    """Retrain all 52 word HMMs on 100% of 20 Train speakers and persist models."""
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_word: dict[str, list[np.ndarray]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        by_word[sample.word_code].append(base_feats[idx])
        if use_speed_aug:
            for factor in SPEED_FACTORS:
                by_word[sample.word_code].append(aug_feats[factor][idx])

    if workers > 1:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            fitted = Parallel(n_jobs=min(workers, len(WORD_CODES)))(
                delayed(_fit_one_word)(code, by_word[code], n_states, n_mix, seed)
                for code in WORD_CODES
            )
    else:
        fitted = [_fit_one_word(code, by_word[code], n_states, n_mix, seed) for code in WORD_CODES]

    models_by_code = dict(fitted)
    em_histories: dict[str, list[float]] = {}
    em_iters: dict[str, int] = {}

    for code in WORD_CODES:
        model = models_by_code[code]
        joblib.dump(model, model_dir / f"model_{code}.pkl")
        hist = [float(v) for v in model.monitor_.history]
        em_histories[code] = hist
        em_iters[code] = len(hist)

    metadata = {
        "task": "BT4",
        "selected_tag": "BEST_QUAN_LOCKED_CV",
        "pipeline": "Var_B_STE + per_frame DC + MFCC-39 (40 mel, width=5 nearest) + utt_cmn + speed(0.9,1.1)",
        "n_mfcc": 39,
        "n_states": n_states,
        "n_mixes": n_mix,
        "cmvn": "utt_cmn",
        "aug": "speed" if use_speed_aug else "none",
        "speed_factors": list(SPEED_FACTORS) if use_speed_aug else [],
        "seed": seed,
        "n_train_speakers": len({s.speaker_id for s in samples}),
        "n_train_files": len(samples),
        "n_train_sequences_total": sum(len(v) for v in by_word.values()),
        "word_codes": list(WORD_CODES),
        "word_names": word_names,
        "em_iters_min": min(em_iters.values()),
        "em_iters_median": float(np.median(list(em_iters.values()))),
        "em_iters_max": max(em_iters.values()),
    }

    bundle = {
        "labels": list(WORD_CODES),
        "models": models_by_code,
        "word_names": word_names,
        "metadata": metadata,
    }
    joblib.dump(bundle, model_dir / "bt4_bundle.joblib", compress=3)
    (model_dir / "bt4_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_em_curves(
        histories=em_histories,
        title=f"Đường hội tụ EM — BT4 52 Mô hình Từ lệnh (Best Quân: MFCC-39, S={n_states}, M={n_mix}, speed)",
        save_path=output_dir / "em_curves_bt4.png",
        max_legend=10,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BT4 52-word HMM models (Best Quan).")
    parser.add_argument("--train_dir", type=Path, default=Path("data/BT4_Words_Train"))
    parser.add_argument("--model_dir", type=Path, default=Path("models/bt4"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/bt4"))
    parser.add_argument("--n_states", type=int, default=4)
    parser.add_argument("--n_mixes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip_grid", action="store_true")
    parser.add_argument(
        "--full_gmm_grid",
        action="store_true",
        help="Also run M=2,3 GMM cells in addition to default M=1 grid (takes ~2-3h on CPU).",
    )
    args = parser.parse_args()

    t_total = time.perf_counter()
    samples, word_names = load_bt4_dataset(args.train_dir, target_sr=16000, require_labels=True)
    n_spk = len({s.speaker_id for s in samples})
    print(
        f"[BT4 Train] Loaded {n_spk} speakers / {len(samples)} WAVs "
        f"(word names parsed: {len(word_names)}/52)",
        flush=True,
    )

    t_feat = time.perf_counter()
    base_feats = [extract_bt4_mfcc39(s.signal, sr=s.sr, speed=1.0, apply_utt_cmn=True) for s in samples]
    aug_feats = {
        factor: [extract_bt4_mfcc39(s.signal, sr=s.sr, speed=factor, apply_utt_cmn=True) for s in samples]
        for factor in SPEED_FACTORS
    }
    print(f"[BT4 Train] Feature extraction + speed aug ready in {time.perf_counter() - t_feat:.2f}s", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_rows: list[dict[str, Any]] = []
    best_oof_summary: dict[str, Any] | None = None

    if not args.skip_grid:
        grid_specs = (
            DEFAULT_CV_GRID_SPECS + GMM_CV_GRID_SPECS
            if args.full_gmm_grid
            else DEFAULT_CV_GRID_SPECS
        )
        print(
            f"[BT4 Train] Running {len(grid_specs)}-cell 5-fold GroupKFold CV grid "
            f"(full_gmm_grid={args.full_gmm_grid}, workers={args.workers})...",
            flush=True,
        )
        for n_states, n_mix, use_aug in grid_specs:
            is_selected = (n_states == args.n_states and n_mix == args.n_mixes and use_aug)
            res = evaluate_bt4_cv(
                samples=samples,
                base_feats=base_feats,
                aug_feats=aug_feats,
                n_states=n_states,
                n_mix=n_mix,
                use_speed_aug=use_aug,
                seed=args.seed,
                workers=args.workers,
            )
            if is_selected and res["status"] == "EXECUTED":
                best_oof_summary = res

            row = {
                "nStates": n_states,
                "nMixes": n_mix,
                "Aug": "speed(0.9,1.1)" if use_aug else "none",
                "Status": res["status"],
                "Correct": res["n_correct"],
                "Total": res["n_total"],
                "CV_Overall (%)": res["accuracy_pct"] if res["accuracy_pct"] is not None else "",
                "CV_OLD_2017 (%)": res["old_2017_pct"] if res["old_2017_pct"] is not None else "",
                "CV_NEW_2024 (%)": res["new_2024_pct"] if res["new_2024_pct"] is not None else "",
                "Gap_pp": res["subgroup_gap_pp"] if res["subgroup_gap_pp"] is not None else "",
                "Macro_F1 (%)": res["macro_f1_pct"] if res["macro_f1_pct"] is not None else "",
                "Worst_Spk (%)": res["worst_speaker_pct"] if res["worst_speaker_pct"] is not None else "",
                "Runtime (s)": res["runtime_sec"],
                "Selected": "YES (Best Quan)" if is_selected else "",
                "Note": res["error"],
            }
            grid_rows.append(row)
            _save_csv(grid_rows, args.output_dir / "cv_grid_bt4.csv")
            status_str = (
                f"Overall={res['accuracy_pct']:.2f}% (OLD={res['old_2017_pct']:.2f}%, NEW={res['new_2024_pct']:.2f}%)"
                if res["status"] == "EXECUTED"
                else f"FAILED ({res['error']})"
            )
            mark = "  <-- LOCKED" if is_selected else ""
            print(
                f"  [CV] S={n_states} | M={n_mix} | aug={'speed' if use_aug else 'none ':5s} -> "
                f"{status_str} [{res['runtime_sec']:.1f}s]{mark}",
                flush=True,
            )

    if best_oof_summary is None:
        best_oof_summary = evaluate_bt4_cv(
            samples=samples,
            base_feats=base_feats,
            aug_feats=aug_feats,
            n_states=args.n_states,
            n_mix=args.n_mixes,
            use_speed_aug=True,
            seed=args.seed,
            workers=args.workers,
        )

    _save_csv(best_oof_summary["oof_records"], args.output_dir / "oof_predictions_best_quan.csv")
    np.savetxt(
        args.output_dir / "confusion_matrix_52x52_oof.csv",
        best_oof_summary["cm"],
        fmt="%d",
        delimiter=",",
        header=",".join(WORD_CODES),
        comments="",
    )
    plot_confusion_matrix(
        cm=best_oof_summary["cm"],
        labels=list(WORD_CODES),
        title=(
            f"Ma trận Nhầm lẫn 52x52 OOF CV — BT4 Best Quân "
            f"(Overall = {best_oof_summary['accuracy_pct']:.2f}% | "
            f"OLD = {best_oof_summary['old_2017_pct']:.2f}% | NEW = {best_oof_summary['new_2024_pct']:.2f}%)"
        ),
        save_path=args.output_dir / "cm_bt4_oof_52x52.png",
        highlight=True,
    )

    spk_rows = [
        {
            "Speaker": spk,
            "Cohort": "OLD_2017" if spk in BT4_OLD_2017 else "NEW_2024",
            "OOF_Accuracy (%)": acc,
        }
        for spk, acc in best_oof_summary["by_speaker"].items()
    ]
    _save_csv(spk_rows, args.output_dir / "speaker_summary_bt4.csv")

    metadata = train_final_bt4_models(
        samples=samples,
        word_names=word_names,
        base_feats=base_feats,
        aug_feats=aug_feats,
        n_states=args.n_states,
        n_mix=args.n_mixes,
        use_speed_aug=True,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        workers=args.workers,
    )
    metadata["selected_cv"] = {
        "overall_pct": best_oof_summary["accuracy_pct"],
        "old_2017_pct": best_oof_summary["old_2017_pct"],
        "new_2024_pct": best_oof_summary["new_2024_pct"],
        "subgroup_gap_pp": best_oof_summary["subgroup_gap_pp"],
        "macro_f1_pct": best_oof_summary["macro_f1_pct"],
        "worst_speaker_pct": best_oof_summary["worst_speaker_pct"],
    }
    metadata["total_train_runtime_sec"] = round(time.perf_counter() - t_total, 2)

    (args.model_dir / "bt4_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output_dir / "summary_bt4_train.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[BT4 Train] Done in {metadata['total_train_runtime_sec']:.2f}s | "
        f"Best Quan 5-fold CV = {best_oof_summary['accuracy_pct']:.2f}% "
        f"(OLD={best_oof_summary['old_2017_pct']:.2f}%, NEW={best_oof_summary['new_2024_pct']:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
