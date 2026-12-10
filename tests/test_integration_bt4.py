"""Integration tests for the final BT4 MFCC–GMM-HMM pipeline."""

import shutil
from pathlib import Path

import numpy as np

from src.bt4_hmm_words.dataset import read_labels, read_recordings, validate_training_set
from src.bt4_hmm_words.features import extract_features
from src.bt4_hmm_words.hmm import decode, train_models
from src.bt4_hmm_words.hmm_predict import predict_bt4_directory


def test_bt4_dataset_integrity_and_word_names() -> None:
    train_dir = Path("data/BT4_Words_Train")
    labels = read_labels(train_dir / "TextLabels.docx")
    samples = read_recordings(train_dir, labels)
    validate_training_set(samples)
    assert len(samples) == 1040
    assert len({item.speaker for item in samples}) == 20
    assert len(labels) == 52 and labels["VC001"] == "Chủ"


def test_bt4_band_cmn_feature_contract() -> None:
    x = extract_features(Path("data/BT4_Words_Train/A/A01.wav")).frames
    assert x.ndim == 2 and x.shape[1] == 39 and x.shape[0] >= 4
    assert np.allclose(x[:, 1:13].mean(axis=0), 0.0, atol=1e-9)
    assert np.isfinite(x).all()


def test_bt4_bakis_hmm_invariants() -> None:
    rng = np.random.default_rng(42)
    sequences = [rng.normal(size=(20, 39)) for _ in range(6)]
    model = train_models(sequences, ["VC001"] * 6, states=4, mixes=1, iterations=15, seed=42)
    paths = decode(model, "VC001", sequences[0])
    assert len(paths) == 20 and paths[0] == 0
    assert set(np.diff(paths)) <= {0, 1}
    assert model.self_probability[0, -1] == 1
    assert np.allclose(model.weights.sum(axis=-1), 1)


def test_bt4_exam_cli_nested_and_flat_layouts(tmp_path: Path) -> None:
    model_dir = Path("models/bt4")
    assert (model_dir / "model.npz").is_file()
    src_dir = Path("data/BT4_Words_Train/A")
    nested_dir = tmp_path / "exam_nested" / "A"
    nested_dir.mkdir(parents=True)
    for idx in range(1, 7):
        shutil.copy2(src_dir / f"A{idx:02d}.wav", nested_dir)

    out_nested = tmp_path / "out_nested"
    stats = predict_bt4_directory(nested_dir.parent, model_dir, out_nested)
    assert stats["n_files"] == stats["n_labeled"] == 6
    assert (out_nested / "predictions_bt4.csv").is_file()
    assert (out_nested / "viterbi_5_samples.png").is_file()
    assert (out_nested / "cm_bt4_test_52x52.png").is_file()
    assert len(list((out_nested / "viterbi").glob("*.csv"))) == 5

    flat_dir = tmp_path / "exam_flat"
    flat_dir.mkdir()
    lines = ["file,label"]
    for idx in range(1, 6):
        name = f"unknown_{idx:03d}.wav"
        shutil.copy2(src_dir / f"A{idx:02d}.wav", flat_dir / name)
        lines.append(f"{name},VC{idx:02d}")
    labels_csv = flat_dir / "labels.csv"
    labels_csv.write_text("\n".join(lines), encoding="utf-8")

    out_flat = tmp_path / "out_flat"
    stats = predict_bt4_directory(flat_dir, model_dir, out_flat, labels_csv=labels_csv)
    assert stats["n_files"] == stats["n_labeled"] == 5
    assert (out_flat / "predictions_bt4.csv").is_file()
    assert (out_flat / "runtime_report.json").is_file()
