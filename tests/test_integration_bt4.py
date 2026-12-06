"""Integration tests for BT4 52-word dataset, Best Quan features, and exam CLI."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from src.bt4_hmm_words.dataset_words import (
    BT4_NEW_2024,
    BT4_OLD_2017,
    WORD_CODES,
    load_bt4_dataset,
    load_word_names,
)
from src.bt4_hmm_words.features_bt4 import extract_bt4_mfcc39, speed_perturb
from src.bt4_hmm_words.hmm_models import decode_viterbi_winner, fit_bakis_hmm
from src.bt4_hmm_words.hmm_predict import predict_bt4_directory


def test_bt4_dataset_integrity_and_word_names() -> None:
    train_dir = Path("data/BT4_Words_Train")
    samples, word_names = load_bt4_dataset(train_dir, require_labels=True)
    speakers = {s.speaker_id for s in samples}
    codes = {s.word_code for s in samples}

    assert len(samples) == 1040
    assert len(speakers) == 20
    assert speakers == (BT4_OLD_2017 | BT4_NEW_2024)
    assert codes == set(WORD_CODES)
    assert len(word_names) == 52
    assert load_word_names(train_dir / "TextLabels.docx")["VC01"]


def test_best_quan_feature_pipeline_contract() -> None:
    samples, _ = load_bt4_dataset(Path("data/BT4_Words_Train"), require_labels=True)
    sample = samples[0]

    x_base = extract_bt4_mfcc39(sample.signal, sr=sample.sr, speed=1.0, apply_utt_cmn=True)
    assert x_base.ndim == 2 and x_base.shape[1] == 39 and x_base.shape[0] >= 4
    assert np.allclose(x_base.mean(axis=0), 0.0, atol=1e-9)
    assert np.isfinite(x_base).all()

    slow = speed_perturb(sample.signal, 0.9)
    fast = speed_perturb(sample.signal, 1.1)
    assert len(slow) > len(sample.signal) > len(fast)

    x_slow = extract_bt4_mfcc39(sample.signal, sr=sample.sr, speed=0.9, apply_utt_cmn=True)
    assert x_slow.shape[1] == 39


def test_bt4_bakis_hmm_invariants() -> None:
    rng = np.random.default_rng(42)
    seqs = [rng.normal(size=(20, 39)) for _ in range(6)]
    model = fit_bakis_hmm(seqs, n_states=4, n_mix=1, n_iter=15, seed=42)
    assert np.allclose(np.tril(model.transmat_, k=-1), 0.0)
    dec = decode_viterbi_winner({"VC01": model}, ["VC01"], seqs[0])
    assert len(dec["states"]) == 20
    assert all(dec["states"][i] <= dec["states"][i + 1] for i in range(19))


def test_bt4_exam_cli_nested_and_flat_layouts(tmp_path: Path) -> None:
    model_dir = Path("models/bt4")
    if not (model_dir / "bt4_bundle.joblib").exists():
        return

    src_dir = Path("data/BT4_Words_Train/A")
    # 1. Nested speaker layout (<Spk>/<Spk>01.wav)
    nested_dir = tmp_path / "exam_nested" / "A"
    nested_dir.mkdir(parents=True)
    for idx in range(1, 7):
        shutil.copy2(src_dir / f"A{idx:02d}.wav", nested_dir / f"A{idx:02d}.wav")

    out_nested = tmp_path / "out_nested"
    rep_nested = predict_bt4_directory(
        test_dir=tmp_path / "exam_nested",
        model_dir=model_dir,
        output_dir=out_nested,
    )
    assert rep_nested["n_files"] == 6
    assert rep_nested["n_labeled"] == 6
    assert (out_nested / "predictions_bt4.csv").exists()
    assert (out_nested / "viterbi_5_samples.png").exists()
    assert (out_nested / "cm_bt4_test_52x52.png").exists()

    # 2. Flat directory with external labels_csv (exam fallback mode)
    flat_dir = tmp_path / "exam_flat"
    flat_dir.mkdir(parents=True)
    csv_lines = ["file,label"]
    for idx in range(1, 6):
        fname = f"unknown_{idx:03d}.wav"
        shutil.copy2(src_dir / f"A{idx:02d}.wav", flat_dir / fname)
        csv_lines.append(f"{fname},VC{idx:02d}")
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("\n".join(csv_lines), encoding="utf-8")

    out_flat = tmp_path / "out_flat"
    rep_flat = predict_bt4_directory(
        test_dir=flat_dir,
        model_dir=model_dir,
        output_dir=out_flat,
        labels_csv=labels_csv,
    )
    assert rep_flat["n_files"] == 5
    assert rep_flat["n_labeled"] == 5
    assert (out_flat / "predictions_bt4.csv").exists()
    assert (out_flat / "runtime_report.json").exists()
