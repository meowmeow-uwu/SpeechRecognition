"""Evaluation metrics and CSV reporting utilities shared across BT1 - BT4."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_predictions(
    records: list[dict[str, Any]],
    labels: Sequence[str],
    save_csv_path: str | Path | None = None,
) -> tuple[float, np.ndarray]:
    """Compute accuracy (%) and confusion matrix, optionally saving a UTF-8-SIG CSV log.

    Parameters
    ----------
    records:
        List of prediction dicts containing at least ``"true"`` and ``"pred"`` keys.
    labels:
        Ordered list of canonical class labels defining confusion matrix axes.
    save_csv_path:
        Optional destination path for the per-file prediction log (with ``result`` column
        set to ``"Đúng"`` or ``"Sai"``).

    Returns
    -------
    tuple[float, np.ndarray]
        ``(accuracy_pct, cm)`` where ``accuracy_pct`` is in ``[0.0, 100.0]`` and
        ``cm`` has shape ``(len(labels), len(labels))`` with ``dtype=int``.
    """
    label_list = list(labels)
    label_to_idx = {label: idx for idx, label in enumerate(label_list)}
    cm = np.zeros((len(label_list), len(label_list)), dtype=int)

    enriched: list[dict[str, Any]] = []
    correct = 0

    for rec in records:
        true_lbl = rec["true"]
        pred_lbl = rec["pred"]
        is_correct = true_lbl == pred_lbl
        if is_correct:
            correct += 1
        row = dict(rec)
        row["result"] = "Đúng" if is_correct else "Sai"
        enriched.append(row)
        if true_lbl in label_to_idx and pred_lbl in label_to_idx:
            cm[label_to_idx[true_lbl], label_to_idx[pred_lbl]] += 1

    if save_csv_path is not None:
        _write_csv(enriched, Path(save_csv_path))

    accuracy_pct = (correct / len(records) * 100.0) if records else 0.0
    return float(accuracy_pct), cm


def save_summary_table(rows: list[dict[str, Any]], save_csv_path: str | Path) -> None:
    """Save experiment summary rows to a UTF-8-SIG CSV file."""
    _write_csv(rows, Path(save_csv_path))


def compute_classification_metrics(
    records: list[dict[str, Any]],
    labels: Sequence[str],
) -> dict[str, float | int]:
    """Compute accuracy (%), Macro-F1 (%), worst-class recall (%), and speaker spread."""
    if not records:
        return {
            "accuracy_pct": 0.0,
            "macro_f1_pct": 0.0,
            "worst_class_recall_pct": 0.0,
            "n_correct": 0,
            "n_total": 0,
            "n_speakers": 0,
            "worst_speaker_acc_pct": 0.0,
        }

    label_list = list(labels)
    y_true = [r["true"] for r in records]
    y_pred = [r["pred"] for r in records]
    acc_pct, cm = evaluate_predictions(records, labels=label_list, save_csv_path=None)

    row_sums = cm.sum(axis=1)
    valid = row_sums > 0
    recalls = np.diag(cm)[valid] / row_sums[valid]
    worst_recall_pct = float(np.min(recalls) * 100.0) if recalls.size > 0 else 0.0
    macro_f1_pct = float(
        f1_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0) * 100.0
    )

    by_spk: dict[str, list[int]] = defaultdict(list)
    for r in records:
        spk = str(r.get("speaker", "") or "")
        if spk:
            by_spk[spk].append(int(r["true"] == r["pred"]))

    worst_spk_pct = (
        float(min(np.mean(vals) for vals in by_spk.values()) * 100.0)
        if by_spk
        else acc_pct
    )
    n_correct = int(sum(1 for r in records if r["true"] == r["pred"]))
    return {
        "accuracy_pct": round(acc_pct, 4),
        "macro_f1_pct": round(macro_f1_pct, 4),
        "worst_class_recall_pct": round(worst_recall_pct, 4),
        "n_correct": n_correct,
        "n_total": len(records),
        "n_speakers": len(by_spk),
        "worst_speaker_acc_pct": round(worst_spk_pct, 4),
    }
