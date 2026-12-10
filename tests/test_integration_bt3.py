"""Integration tests for src/core/{metrics, plotting} and BT3 HMM pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.bt3_hmm_vowels.hmm_models import decode_viterbi_winner, fit_bakis_hmm
from src.bt3_hmm_vowels.hmm_predict import evaluate_bt3_directory
from src.core.dataset_vowels import VOWELS, load_vowel_dataset
from src.core.metrics import compute_classification_metrics, evaluate_predictions, save_summary_table
from src.core.plotting import (
    plot_confusion_matrix,
    plot_em_curves,
    plot_viterbi_samples,
    plot_vowel_vectors,
)


def test_metrics_and_summary_contract(tmp_path: Path) -> None:
    records = [
        {"file": "a.wav", "speaker": "spk1", "true": "a", "pred": "a"},
        {"file": "e.wav", "speaker": "spk1", "true": "e", "pred": "i"},
        {"file": "i.wav", "speaker": "spk2", "true": "i", "pred": "i"},
    ]
    pred_csv = tmp_path / "preds.csv"
    acc, cm = evaluate_predictions(records, labels=VOWELS, save_csv_path=pred_csv)
    assert pred_csv.exists()
    assert abs(acc - (2 / 3 * 100.0)) < 1e-6
    assert cm.shape == (5, 5)
    assert cm[0, 0] == 1 and cm[1, 2] == 1 and cm[2, 2] == 1

    summary_csv = tmp_path / "summary.csv"
    save_summary_table([{"Metric": "Acc", "Value": round(acc, 2)}], summary_csv)
    assert summary_csv.exists()

    stats = compute_classification_metrics(records, labels=VOWELS)
    assert stats["n_correct"] == 2
    assert stats["n_total"] == 3
    assert stats["n_speakers"] == 2


def test_plotting_utilities_render_nonempty_pngs(tmp_path: Path) -> None:
    vecs = {f"/{v}/": np.linspace(0.0, idx + 1.0, 13) for idx, v in enumerate(VOWELS)}
    p1 = tmp_path / "vecs.png"
    plot_vowel_vectors(vecs, "Vectors", "Index", "Value", p1)
    assert p1.exists() and p1.stat().st_size > 1000

    cm = np.eye(5, dtype=int) * 14
    cm[1, 2] = 2
    cm[1, 1] = 12
    p2 = tmp_path / "cm.png"
    plot_confusion_matrix(cm, [f"/{v}/" for v in VOWELS], "CM 5x5", p2, highlight=True)
    assert p2.exists() and p2.stat().st_size > 1000

    p3 = tmp_path / "em.png"
    plot_em_curves({f"/{v}/": [-500.0, -400.0, -350.0] for v in VOWELS}, "EM", p3)
    assert p3.exists() and p3.stat().st_size > 1000

    p4 = tmp_path / "viterbi.png"
    plot_viterbi_samples(
        [
            {
                "file": "spk1/a.wav",
                "truth": "a",
                "prediction": "a",
                "logprob": -120.5,
                "states": [0, 0, 1, 1, 2, 3, 3],
                "n_states": 4,
                "energy": [0.1, 0.4, 0.8, 1.0, 0.9, 0.5, 0.2],
            }
        ],
        "Viterbi",
        p4,
    )
    assert p4.exists() and p4.stat().st_size > 1000


def test_bakis_hmm_gaussian_and_gmm_invariants() -> None:
    rng = np.random.default_rng(42)
    seqs = [rng.normal(loc=0.0, scale=1.0, size=(24, 13)) for _ in range(8)]

    for n_mix in (1, 2):
        model = fit_bakis_hmm(seqs, n_states=4, n_mix=n_mix, n_iter=20, seed=42)
        # Upper-triangular left-to-right Bakis invariant: zero backward transitions
        assert np.allclose(np.tril(model.transmat_, k=-1), 0.0)
        assert np.allclose(model.transmat_.sum(axis=1), 1.0)
        assert model.startprob_[0] > 0.99

        decoded = decode_viterbi_winner({"a": model}, ["a"], seqs[0])
        states = decoded["states"]
        assert len(states) == len(seqs[0])
        assert all(states[i] <= states[i + 1] for i in range(len(states) - 1))


def test_bt3_speaker_disjoint_and_saved_models(tmp_path: Path) -> None:
    train_dir = Path("data/NguyenAmHuanLuyen-16k")
    test_dir = Path("data/NguyenAmKiemThu-16k")
    model_dir = Path("models/bt3")

    train_samples = load_vowel_dataset(train_dir, target_sr=16000)
    test_samples = load_vowel_dataset(test_dir, target_sr=16000)
    train_spks = {s.speaker_id for s in train_samples}
    test_spks = {s.speaker_id for s in test_samples}
    assert len(train_spks) == 28
    assert len(test_spks) == 14
    assert not (train_spks & test_spks)

    if (model_dir / "bt3_metadata.json").exists():
        summary = evaluate_bt3_directory(test_dir=test_dir, model_dir=model_dir, output_dir=tmp_path)
        assert summary["n_total"] == 70
        assert summary["accuracy_pct"] >= 80.0
        assert (tmp_path / "predictions_bt3_test.csv").exists()
        assert (tmp_path / "cm_bt3_test.png").exists()
        assert (tmp_path / "viterbi_5_samples.png").exists()
