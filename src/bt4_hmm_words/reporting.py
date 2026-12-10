"""Export predictions, confusion matrices and state paths for Bài 4."""

import csv
import json
import random
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from .features import HOP_SAMPLES, SAMPLE_RATE, read_signal
from .hmm import decode


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_predictions(output, records, features, indices, predictions, banks, labels, seed, split,
                      exam=False):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in indices:
        item = records[index]
        predicted, score, fold = predictions[index]
        wav = item.path.name if item.speaker == "-" else f"{item.speaker}/{item.path.name}"
        correct = int(item.label_id == predicted) if item.label_id else ""
        rows.append((wav, item.speaker, item.label_id, item.word,
                     predicted, labels[predicted], correct, score, fold))
    write_csv(output / ("predictions_bt4.csv" if exam else "predictions.csv"),
              ["wav", "speaker", "true_id", "true_word", "predicted_id", "predicted_word",
               "correct", "forward_log_likelihood", "fold"], rows)
    labeled = [row for row in rows if row[2]]
    codes = sorted(labels)
    errors = Counter((row[2], row[4]) for row in labeled if not row[6])
    hits = sum(row[6] for row in labeled)
    summary = {
        "split": split, "recordings": len(rows), "correct": hits,
        "n_files": len(rows), "n_labeled": len(labeled),
        "accuracy_pct": 100 * hits / len(labeled) if labeled else None,
        "speakers": sorted({records[index].speaker for index in indices}),
        "most_confused": [
            {"true_id": truth, "true_word": labels[truth], "predicted_id": guess,
             "predicted_word": labels[guess], "count": count}
            for (truth, guess), count in errors.most_common(10)
        ],
    }
    sample_positions = random.Random(seed).sample(range(len(rows)), k=min(5, len(rows)))
    examples = [indices[position] for position in sample_positions]
    summary["viterbi_samples"] = [rows[position][0] for position in sample_positions]
    if labeled:
        matrix = confusion_matrix([row[2] for row in labeled], [row[4] for row in labeled], labels=codes)
        write_csv(output / "confusion_counts.csv", ["true / predicted", *codes],
                  ([code, *counts] for code, counts in zip(codes, matrix)))
        figure_name = "cm_bt4_test_52x52.png" if exam else "confusion_matrix.png"
        plot_confusion(output / figure_name, codes, matrix, split)
        summary.update(write_accuracy_breakdown(output, labeled, labels, matrix))
    if not exam:
        write_json(output / "metrics.json", summary)
    state_dir = output / "viterbi"
    state_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 2.5 * len(examples)), squeeze=False,
                             sharex="row", layout="constrained")
    for number, index in enumerate(examples, 1):
        item = records[index]
        predicted, _, fold = predictions[index]
        bank = banks[fold]
        states = decode(bank, predicted, features[index].frames) + 1
        path = state_dir / f"{number:02d}_{item.path.stem}"
        draw_path(axes[number - 1], path, item, features[index], predicted, labels[predicted],
                  states, bank.means.shape[1])
        if not exam:
            plot_path(path, item, features[index], predicted, labels[predicted], states,
                      bank.means.shape[1], split)
    fig.suptitle(split)
    fig.savefig(output / "viterbi_5_samples.png", dpi=160)
    plt.close(fig)
    return summary


def write_accuracy_breakdown(output, rows, labels, matrix):
    classes = [(code, labels[code], int(total), int(hit), float(100 * hit / total))
               for code, total, hit in zip(sorted(labels), matrix.sum(axis=1), np.diag(matrix))
               if total]
    write_csv(output / "per_word_accuracy.csv", ["word_id", "word", "recordings", "correct", "accuracy_pct"],
              sorted(classes, key=lambda row: (-row[4], row[0])))
    totals = Counter(row[1] for row in rows)
    hits = Counter(row[1] for row in rows if int(row[6]))
    write_csv(output / "per_speaker_accuracy.csv", ["speaker", "recordings", "correct", "accuracy_pct"],
              ((speaker, total, hits[speaker], 100 * hits[speaker] / total)
               for speaker, total in sorted(totals.items())))
    best = max(row[4] for row in classes)
    worst = min(row[4] for row in classes)
    return {
        "best_recognized": [{"word_id": code, "word": word, "accuracy_pct": accuracy}
                            for code, word, _, _, accuracy in classes if accuracy == best],
        "least_recognized": [{"word_id": code, "word": word, "accuracy_pct": accuracy}
                             for code, word, _, _, accuracy in classes if accuracy == worst],
    }


def plot_confusion(path, codes, matrix, split):
    fig, ax = plt.subplots(figsize=(13, 11), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest", vmin=0)
    ticks = np.arange(len(codes))
    ax.set_xticks(ticks, codes, rotation=90, fontsize=7)
    ax.set_yticks(ticks, codes, fontsize=7)
    totals = matrix.sum(axis=1)
    valid = totals > 0
    accuracy = np.divide(np.diag(matrix), totals, out=np.zeros(len(codes)), where=valid)
    best, worst = accuracy[valid].max(), accuracy[valid].min()
    if best != worst:
        for i, label in enumerate(ax.get_yticklabels()):
            if valid[i] and accuracy[i] in (best, worst):
                label.set_color("#0b694e" if accuracy[i] == best else "#a33425")
                label.set_fontweight("bold")
        ax.text(0, -0.14, "Nhãn xanh: tỷ lệ đúng cao nhất  ·  Nhãn đỏ: tỷ lệ đúng thấp nhất",
                transform=ax.transAxes, fontsize=9)
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn chuẩn", title=f"Ma trận nhầm lẫn · {split}")
    fig.colorbar(image, ax=ax, label="Số bản ghi", shrink=0.8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_path(axes, path, item, features, code, word, states, n_states):
    waveform, state = axes
    signal = read_signal(item.path)
    # With center=False, the Hamming window is centered in a 512-sample FFT frame.
    time = (features.speech_start + 256 + HOP_SAMPLES * np.arange(len(states))) / SAMPLE_RATE
    write_csv(path.with_suffix(".csv"), ["time_seconds", "state"], zip(time, states))
    waveform.plot(np.arange(len(signal)) / SAMPLE_RATE, signal, linewidth=0.6, color="#2563a3")
    waveform.axvspan(features.speech_start / SAMPLE_RATE, features.speech_end / SAMPLE_RATE,
                     color="#eaad48", alpha=0.16, label="Đoạn đưa vào MFCC")
    waveform.legend(loc="upper right")
    waveform.set(title=f"{item.path.name} · chuẩn {item.word or 'chưa có nhãn'}", ylabel="Biên độ")
    state.step(time, states, where="mid", color="#b04531", linewidth=1.7)
    state.set(title=f"Dự đoán {code} · {word}", yticks=range(1, n_states + 1), ylim=(0.5, n_states + 0.5),
              xlabel="Thời gian (s)", ylabel="Trạng thái")
    state.grid(alpha=0.25)


def plot_path(path, item, features, code, word, states, n_states, split):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, layout="constrained")
    draw_path(axes, path, item, features, code, word, states, n_states)
    fig.suptitle(split)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def write_convergence(output, bank, labels):
    write_csv(output / "em_log_likelihood.csv", ["word_id", "word", "iteration", "log_likelihood"],
              ((code, labels[code], step, value) for code, history in zip(bank.labels, bank.histories)
               for step, value in enumerate(history)))
    fig, (overview, examples) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    highlighted = range(0, len(bank.labels), 13)
    for i, (code, data) in enumerate(zip(bank.labels, bank.histories)):
        changes = np.array(data) - data[0]
        overview.plot(changes, color="#4178a4", linewidth=0.85, alpha=0.4)
        if i in highlighted:
            examples.plot(data, marker=".", label=f"{code} · {labels[code]}")
    overview.set(ylabel="Log-likelihood tăng so với lúc khởi tạo", title="Toàn bộ 52 mô hình")
    examples.set(ylabel="Tổng log-likelihood", title="Bốn mô hình minh họa")
    examples.legend()
    for ax in (overview, examples):
        ax.set_xlabel("Vòng EM (0 là khởi tạo)")
        ax.grid(alpha=0.25)
    fig.savefig(output / "em_convergence.png", dpi=160)
    plt.close(fig)
