"""Train with speaker-grouped cross-validation or evaluate the saved Bài 4 models."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .dataset import ROOT, read_labels, read_recordings, read_test_recordings, validate_training_set
from .features import extract_features
from .hmm import load_models, predict, save_models, train_models
from .reporting import write_convergence, write_csv, write_json, write_predictions


DATA = ROOT / "data" / "BT4_Words_Train"
TRAIN_SUBDIR = Path(".")
OUTPUT = ROOT / "outputs" / "bt4"
MODEL_DIR = ROOT / "models" / "bt4"
TEST_OUTPUT = ROOT / "outputs" / "bt4_pred"
SEED = 42


def train(args):
    train_dir = args.train_dir or args.data_dir / TRAIN_SUBDIR
    labels_file = train_dir / "TextLabels.docx" if (train_dir / "TextLabels.docx").exists() else (
        args.data_dir / "TextLabels.docx"
    )
    labels = read_labels(labels_file)
    records = read_recordings(train_dir, labels)
    validate_training_set(records)
    groups = np.array([item.speaker for item in records])
    targets = np.array([item.label_id for item in records])
    print(f"Trích xuất MFCC cho {len(records)} bản ghi…", flush=True)
    features = [extract_features(item.path) for item in records]
    sequences = [item.frames for item in features]
    folds = list(GroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
                 .split(targets, groups=groups))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cv_split.csv", ["wav", "speaker", "word_id", "validation_fold"],
              ((f"{records[i].speaker}/{records[i].path.name}", groups[i], targets[i], fold)
               for fold, (_, validation) in enumerate(folds, 1) for i in validation))
    fold_rows, summaries, all_predictions = [], [], []
    best = None
    with threadpool_limits(limits=1):
        for states, mixes in itertools.product(args.states, args.mixes):
            banks, cv_predictions, accuracies = {}, {}, []
            for fold, (fitting, validation) in enumerate(folds, 1):
                bank = train_models([sequences[i] for i in fitting], targets[fitting],
                                    states, mixes, args.iterations, SEED)
                guesses = predict(bank, [sequences[i] for i in validation])
                banks[fold] = bank
                hits = sum(code == targets[i] for i, (code, _) in zip(validation, guesses))
                accuracy = 100 * hits / len(validation)
                accuracies.append(accuracy)
                fold_rows.append((states, mixes, fold, len(fitting), len(validation), hits, accuracy,
                                  " ".join(sorted(set(groups[validation])))))
                cv_predictions.update({i: (code, score, fold)
                                       for i, (code, score) in zip(validation, guesses)})
                print(f"{states} states × {mixes} mixes · fold {fold}/{args.folds} · "
                      f"{hits}/{len(validation)} ({accuracy:.2f}%)", flush=True)
            hits = sum(code == targets[i] for i, (code, _, _) in cv_predictions.items())
            summaries.append((states, mixes, hits, 100 * hits / len(records),
                              float(np.mean(accuracies)), float(np.std(accuracies))))
            all_predictions.extend((states, mixes, fold, f"{groups[i]}/{records[i].path.name}",
                                    targets[i], code, score)
                                   for i, (code, score, fold) in sorted(cv_predictions.items()))
            key = (-hits, states * mixes, states, mixes)
            if best is None or key < best[0]:
                best = (key, states, mixes, cv_predictions, banks)
        _, states, mixes, predictions, banks = best
        write_csv(output / "cv_summary.csv",
                  ["states", "mixes", "correct", "oof_accuracy_pct", "fold_mean_pct", "fold_std_pct"],
                  sorted(summaries, key=lambda row: (-row[2], row[0] * row[1], row[0], row[1])))
        write_csv(output / "cv_folds.csv",
                  ["states", "mixes", "fold", "training_files", "validation_files", "correct",
                   "accuracy_pct", "validation_speakers"], fold_rows)
        write_csv(output / "cv_predictions.csv",
                  ["states", "mixes", "fold", "wav", "true_id", "predicted_id", "forward_log_likelihood"],
                  all_predictions)
        validation = write_predictions(output / "validation", records, features, range(len(records)),
                                       predictions, banks, labels, SEED, "Validation theo người nói")
        print(f"Huấn luyện lại {states} states × {mixes} mixes trên toàn bộ {len(records)} bản ghi…",
              flush=True)
        model = train_models(sequences, targets, states, mixes, args.iterations, SEED)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    save_models(args.model_dir / "model.npz", model)
    write_convergence(output, model, labels)
    write_json(output / "training_summary.json", {
        "frontend": "band_cmn",
        "n_mfcc": 39, "states": states, "mixes": mixes, "training_speakers": sorted(set(groups)),
        "training_recordings": len(records), "cv_folds": args.folds, "seed": SEED,
        "max_em_iterations": args.iterations, "cv_accuracy_pct": validation["accuracy_pct"],
        "selection": "speaker-grouped out-of-fold accuracy; ties favor smaller states × mixes",
    })
    print(f"Validation {validation['accuracy_pct']:.2f}% · Mô hình: {args.model_dir / 'model.npz'}", flush=True)


def predict_bt4_directory(test_dir, model_dir, output_dir, labels_csv=None, *, data_dir=DATA, model=None):
    start = time.perf_counter()
    if test_dir.resolve() == (data_dir / TRAIN_SUBDIR).resolve():
        raise ValueError("Hãy chỉ đường dẫn tới thư mục chứa dữ liệu kiểm thử.")
    labels = read_labels(data_dir / "TextLabels.docx")
    bank = load_models(model or model_dir / "model.npz")
    records = read_test_recordings(test_dir, labels, labels_csv)
    features = [extract_features(item.path) for item in records]
    with threadpool_limits(limits=1):
        predictions = {i: (code, score, None)
                       for i, (code, score) in enumerate(predict(bank, [item.frames for item in features]))}
    metrics = write_predictions(output_dir, records, features, range(len(records)), predictions,
                                {None: bank}, labels, SEED, "Kiểm thử BT4", exam=True)
    metrics["runtime_seconds"] = time.perf_counter() - start
    write_json(output_dir / "runtime_report.json", metrics)
    return metrics


def evaluate(args):
    metrics = predict_bt4_directory(args.test_dir, args.model_dir, args.output_dir, args.labels_csv,
                                    data_dir=args.data_dir, model=args.model)
    if metrics["n_labeled"]:
        print(f"Kiểm thử: {metrics['correct']}/{metrics['n_labeled']} ({metrics['accuracy_pct']:.2f}%)")
    else:
        print(f"Đã nhận dạng {metrics['n_files']} WAV. Tính accuracy khi có nhãn.")
    print(f"Kết quả: {args.output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Chọn cấu hình theo người nói, rồi huấn luyện toàn bộ")
    training.add_argument("--data-dir", type=Path, default=DATA)
    training.add_argument("--train-dir", "--train_dir", type=Path)
    training.add_argument("--model-dir", "--model_dir", type=Path, default=MODEL_DIR)
    training.add_argument("--output-dir", "--output_dir", type=Path, default=OUTPUT)
    training.add_argument("--folds", type=int, choices=range(2, 21), default=5)
    training.add_argument("--states", "--n_states", type=int, nargs="+", choices=range(2, 11), default=[3, 4, 5])
    training.add_argument("--mixes", "--n_mixes", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3])
    training.add_argument("--iterations", type=int, default=20)
    testing = commands.add_parser("evaluate", help="Chạy kiểm thử với mô hình đã lưu")
    testing.add_argument("--data-dir", type=Path, default=DATA)
    testing.add_argument("--test-dir", "--test_dir", type=Path, required=True)
    testing.add_argument("--model", type=Path)
    testing.add_argument("--model-dir", "--model_dir", type=Path, default=MODEL_DIR)
    testing.add_argument("--labels-csv", "--labels_csv", type=Path)
    testing.add_argument("--output-dir", "--output_dir", type=Path, default=TEST_OUTPUT)
    args = parser.parse_args(argv)
    if args.command == "train":
        if args.iterations < 1:
            parser.error("--iterations phải ≥ 1")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
