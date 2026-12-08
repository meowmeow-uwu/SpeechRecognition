"""Train BT3 5-vowel Left-to-Right HMM models with 4-fold Speaker-Disjoint CV.

Uses Danh's ``src/core`` pipeline (STE+ZCR VAD + full active speech MFCC) and
evaluates the full 3x3x3 = 27 grid:
    N_MFCC in {13, 26, 39} x nStates in {3, 4, 5} x nMixes in {1, 2, 3}
Strictly locks the final model configuration on Train CV (default locked 007A:
N_MFCC=13, nStates=4, nMixes=1), retrains on 100% of Train speakers, saves
``models/bt3/model_{a,e,i,o,u}.pkl``, and exports CV table + EM convergence curves.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.bt3_hmm_vowels.hmm_models import SequenceGuardError, fit_bakis_hmm, score_utterance
from src.core.dataset_vowels import VOWELS, VowelSample, load_vowel_dataset
from src.core.features import extract_mfcc_frames
from src.core.metrics import compute_classification_metrics, save_summary_table
from src.core.plotting import plot_em_curves
from src.core.vad import extract_speech_segment


GRID_MFCC = (13, 26, 39)
GRID_STATES = (3, 4, 5)
GRID_MIXES = (1, 2, 3)


def extract_bt3_features(sample: VowelSample, n_mfcc: int) -> np.ndarray:
    """Extract full active-speech MFCC sequence using src/core VAD + librosa MFCC."""
    y_active, _ = extract_speech_segment(sample.signal, sr=sample.sr)
    return extract_mfcc_frames(y_active, sr=sample.sr, n_mfcc=n_mfcc)


def evaluate_cv_config(
    sample_meta: list[tuple[str, str, str]],
    feats_by_idx: list[np.ndarray],
    n_states: int,
    n_mix: int,
    n_folds: int = 4,
    split_seed: int = 42,
    model_seed: int = 42,
    n_iter: int = 100,
    tol: float = 1e-4,
    min_covar: float = 1e-3,
) -> dict[str, Any]:
    """Run 4-fold speaker-disjoint StratifiedGroupKFold CV for one (S, M) cell."""
    groups = np.array([m[1] for m in sample_meta])
    y_labels = np.array([m[2] for m in sample_meta])
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)

    oof_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with threadpool_limits(limits=1):
        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(groups, y_labels, groups)):
            tr_speakers = set(groups[tr_idx])
            va_speakers = set(groups[va_idx])
            if tr_speakers & va_speakers:
                raise RuntimeError(f"Speaker leakage detected in BT3 CV fold {fold_idx}.")

            by_vowel: dict[str, list[np.ndarray]] = defaultdict(list)
            for idx in tr_idx:
                by_vowel[sample_meta[idx][2]].append(feats_by_idx[idx])

            models: dict[str, Any] = {}
            try:
                for vowel in VOWELS:
                    models[vowel] = fit_bakis_hmm(
                        by_vowel[vowel],
                        n_states=n_states,
                        n_mix=n_mix,
                        n_iter=n_iter,
                        tol=tol,
                        min_covar=min_covar,
                        seed=model_seed,
                    )
            except (SequenceGuardError, ArithmeticError, ValueError) as exc:
                return {
                    "status": "FAILED",
                    "error": str(exc),
                    "accuracy_pct": None,
                    "macro_f1_pct": None,
                    "worst_class_recall_pct": None,
                    "n_correct": 0,
                    "n_total": len(sample_meta),
                    "runtime_sec": round(time.perf_counter() - t0, 3),
                }

            for idx in va_idx:
                fname, spk, true_v = sample_meta[idx]
                sc = score_utterance(models, VOWELS, feats_by_idx[idx])
                pred_vowel = VOWELS[int(np.argsort(-sc, kind="stable")[0])]
                oof_records.append(
                    {
                        "fold": fold_idx,
                        "file": fname,
                        "speaker": spk,
                        "true": true_v,
                        "pred": pred_vowel,
                    }
                )

    stats = compute_classification_metrics(oof_records, labels=VOWELS)
    stats["status"] = "EXECUTED"
    stats["error"] = ""
    stats["runtime_sec"] = round(time.perf_counter() - t0, 3)
    return stats


def train_final_models(
    samples: list[VowelSample],
    n_mfcc: int,
    n_states: int,
    n_mix: int,
    model_dir: Path,
    output_dir: Path,
    model_seed: int = 42,
    n_iter: int = 100,
    tol: float = 1e-4,
    min_covar: float = 1e-3,
) -> dict[str, Any]:
    """Retrain 5 final vowel HMMs on 100% of Train speakers and persist artifacts."""
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_vowel: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in samples:
        by_vowel[sample.vowel].append(extract_bt3_features(sample, n_mfcc=n_mfcc))

    em_histories: dict[str, list[float]] = {}
    em_iters: dict[str, int] = {}
    saved_paths: dict[str, str] = {}

    for vowel in VOWELS:
        model = fit_bakis_hmm(
            by_vowel[vowel],
            n_states=n_states,
            n_mix=n_mix,
            n_iter=n_iter,
            tol=tol,
            min_covar=min_covar,
            seed=model_seed,
        )
        model_path = model_dir / f"model_{vowel}.pkl"
        joblib.dump(model, model_path)
        saved_paths[vowel] = str(model_path.as_posix())
        hist = [float(v) for v in model.monitor_.history]
        em_histories[f"/{vowel}/"] = hist
        em_iters[vowel] = len(hist)

    plot_em_curves(
        histories=em_histories,
        title=f"Đường hội tụ EM — BT3 HMM Nguyên âm (MFCC-{n_mfcc}, S={n_states}, M={n_mix})",
        save_path=output_dir / "em_curves_bt3.png",
    )

    metadata = {
        "task": "BT3",
        "selected_tag": "007A_LOCKED_CV",
        "pipeline": "src/core STE+ZCR VAD + full_speech librosa MFCC + SafeBakisHMM",
        "n_mfcc": n_mfcc,
        "n_states": n_states,
        "n_mixes": n_mix,
        "cmvn": "none",
        "n_iter": n_iter,
        "tol": tol,
        "min_covar": min_covar,
        "seed": model_seed,
        "n_train_speakers": len({s.speaker_id for s in samples}),
        "n_train_files": len(samples),
        "vowels": list(VOWELS),
        "model_files": saved_paths,
        "em_iterations": em_iters,
        "em_final_loglik": {k: round(v[-1], 3) for k, v in em_histories.items() if v},
    }
    (model_dir / "bt3_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BT3 5-vowel HMM models (4-fold CV + full Train retrain).")
    parser.add_argument("--train_dir", type=Path, default=Path("data/NguyenAmHuanLuyen-16k"))
    parser.add_argument("--model_dir", type=Path, default=Path("models/bt3"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/bt3"))
    parser.add_argument("--n_mfcc", type=int, default=13, choices=GRID_MFCC)
    parser.add_argument("--n_states", type=int, default=4, choices=GRID_STATES)
    parser.add_argument("--n_mixes", type=int, default=1, choices=GRID_MIXES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip_grid", action="store_true", help="Skip 27-cell CV grid and only retrain locked config.")
    args = parser.parse_args()

    t_total = time.perf_counter()
    samples = load_vowel_dataset(args.train_dir, target_sr=16000)
    n_spk = len({s.speaker_id for s in samples})
    print(f"[BT3 Train] Loaded {n_spk} speakers / {len(samples)} files from {args.train_dir}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_rows: list[dict[str, Any]] = []
    selected_cv_acc: float | None = None

    if not args.skip_grid:
        sample_meta = [(s.filepath.name, s.speaker_id, s.vowel) for s in samples]
        feats_by_dim = {dim: [extract_bt3_features(s, n_mfcc=dim) for s in samples] for dim in GRID_MFCC}
        specs = [(dim, n_states, n_mix) for dim in GRID_MFCC for n_states in GRID_STATES for n_mix in GRID_MIXES]
        print(f"[BT3 Train] Running full {len(specs)}-cell 4-fold CV grid with workers={args.workers}...", flush=True)

        if args.workers > 1:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                res_iter = Parallel(n_jobs=min(args.workers, len(specs)), return_as="generator")(
                    delayed(evaluate_cv_config)(
                        sample_meta=sample_meta,
                        feats_by_idx=feats_by_dim[dim],
                        n_states=n_states,
                        n_mix=n_mix,
                        model_seed=args.seed,
                    )
                    for dim, n_states, n_mix in specs
                )
                results = []
                for (dim, n_states, n_mix), res in zip(specs, res_iter):
                    results.append(res)
                    acc_str = f"{res['accuracy_pct']:.2f}%" if res["accuracy_pct"] is not None else f"FAILED ({res['error']})"
                    print(
                        f"  [CV] MFCC-{dim:2d} | S={n_states} | M={n_mix} -> {acc_str} [{res['runtime_sec']:.1f}s]",
                        flush=True,
                    )
        else:
            results = []
            for dim, n_states, n_mix in specs:
                res = evaluate_cv_config(
                    sample_meta=sample_meta,
                    feats_by_idx=feats_by_dim[dim],
                    n_states=n_states,
                    n_mix=n_mix,
                    model_seed=args.seed,
                )
                results.append(res)
                acc_str = f"{res['accuracy_pct']:.2f}%" if res["accuracy_pct"] is not None else f"FAILED ({res['error']})"
                print(
                    f"  [CV] MFCC-{dim:2d} | S={n_states} | M={n_mix} -> {acc_str} [{res['runtime_sec']:.1f}s]",
                    flush=True,
                )

        for (dim, n_states, n_mix), res in zip(specs, results):
            is_selected = (dim == args.n_mfcc and n_states == args.n_states and n_mix == args.n_mixes)
            if is_selected and res["accuracy_pct"] is not None:
                selected_cv_acc = float(res["accuracy_pct"])
            row = {
                "N_MFCC": dim,
                "nStates": n_states,
                "nMixes": n_mix,
                "Status": res["status"],
                "Correct": res["n_correct"],
                "Total": res["n_total"],
                "CV_Accuracy (%)": round(float(res["accuracy_pct"]), 2) if res["accuracy_pct"] is not None else "",
                "CV_Macro_F1 (%)": round(float(res["macro_f1_pct"]), 2) if res["macro_f1_pct"] is not None else "",
                "Runtime (s)": res["runtime_sec"],
                "Selected": "YES (007A)" if is_selected else "",
                "Note": res["error"],
            }
            grid_rows.append(row)

        save_summary_table(grid_rows, args.output_dir / "cv_grid_27.csv")

    metadata = train_final_models(
        samples=samples,
        n_mfcc=args.n_mfcc,
        n_states=args.n_states,
        n_mix=args.n_mixes,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        model_seed=args.seed,
    )
    metadata["selected_cv_accuracy_pct"] = selected_cv_acc
    metadata["total_train_runtime_sec"] = round(time.perf_counter() - t_total, 3)
    (args.model_dir / "bt3_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output_dir / "summary_bt3_train.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[BT3 Train] Done in {metadata['total_train_runtime_sec']:.2f}s | "
        f"Locked config: MFCC-{args.n_mfcc}, S={args.n_states}, M={args.n_mixes} | "
        f"4-fold CV = {selected_cv_acc}%"
    )


if __name__ == "__main__":
    main()
