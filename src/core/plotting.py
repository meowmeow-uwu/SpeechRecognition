"""Publication-grade plotting utilities shared across BT1 - BT4."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


_PALETTE = [
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4f46e5",
    "#059669",
    "#ea580c",
]


def plot_vowel_vectors(
    vectors_dict: Mapping[str, np.ndarray],
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: str | Path,
) -> None:
    """Plot 5 representative vowel feature vectors on a single coordinate axis."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for idx, (label, vec) in enumerate(vectors_dict.items()):
        arr = np.asarray(vec, dtype=np.float64).ravel()
        color = _PALETTE[idx % len(_PALETTE)]
        marker = "o" if arr.size <= 40 else None
        ax.plot(
            np.arange(arr.size),
            arr,
            linewidth=1.8,
            marker=marker,
            markersize=4.0 if marker else None,
            color=color,
            label=label,
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    ax.set_xlabel(xlabel, fontsize=10, color="#1e293b")
    ax.set_ylabel(ylabel, fontsize=10, color="#1e293b")
    ax.grid(True, which="major", linestyle="-", alpha=0.35, color="#94a3b8")
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle=":", alpha=0.2, color="#cbd5e1")
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    title: str,
    save_path: str | Path,
    highlight: bool = True,
) -> None:
    """Plot confusion matrix (5x5 vowels or 52x52 words) with optional best/worst highlight."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=int)
    label_list = list(labels)
    n_classes = len(label_list)
    is_large = n_classes > 12

    if is_large:
        fig_size = (13.5, 12.0)
        tick_fs = 7.0
        dpi = 200
    else:
        fig_size = (max(6.8, n_classes * 1.15), max(6.0, n_classes * 1.05))
        tick_fs = 10.5
        dpi = 220

    fig, ax = plt.subplots(figsize=fig_size, dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    if is_large:
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    rot = 90 if is_large else 0
    ax.set_xticklabels(label_list, rotation=rot, ha="center", fontsize=tick_fs)
    ax.set_yticklabels(label_list, fontsize=tick_fs)

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=10, labelpad=10, color="#1e293b")
    ax.set_ylabel("Nhãn thực tế (True)", fontsize=10, labelpad=10, color="#1e293b")

    thresh = cm_arr.max() / 2.0 if cm_arr.size > 0 else 0.0
    if not is_large:
        for i in range(n_classes):
            for j in range(n_classes):
                val = int(cm_arr[i, j])
                color = "white" if val > thresh else "#0f172a"
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold" if i == j else "normal",
                )

    subtitle_parts: list[str] = []
    legend_handles: list[patches.Patch] = []

    if highlight and n_classes > 0:
        row_totals = cm_arr.sum(axis=1)
        diag_vals = np.diag(cm_arr)
        err_vals = row_totals - diag_vals
        recalls = np.where(row_totals > 0, diag_vals / np.maximum(row_totals, 1), 0.0)

        best_idx = int(max(range(n_classes), key=lambda i: (recalls[i], diag_vals[i])))
        worst_idx = int(max(range(n_classes), key=lambda i: (err_vals[i], -recalls[i])))

        subtitle_parts.append(
            f"Đúng cao nhất: {label_list[best_idx]} ({diag_vals[best_idx]}/{row_totals[best_idx]})"
        )
        subtitle_parts.append(
            f"Nhầm nhiều nhất: {label_list[worst_idx]} ({err_vals[worst_idx]} lỗi)"
        )

        if not is_large:
            ax.add_patch(
                patches.Rectangle(
                    (best_idx - 0.48, best_idx - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#16a34a",
                    linewidth=2.8,
                )
            )
            legend_handles.append(
                patches.Patch(
                    facecolor="none",
                    edgecolor="#16a34a",
                    linewidth=2.4,
                    label=f"Đúng cao nhất: {label_list[best_idx]} ({diag_vals[best_idx]}/{row_totals[best_idx]})",
                )
            )
            if err_vals[worst_idx] > 0:
                ax.add_patch(
                    patches.Rectangle(
                        (worst_idx - 0.48, worst_idx - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#dc2626",
                        linewidth=2.8,
                    )
                )
                off_row = cm_arr[worst_idx].copy()
                off_row[worst_idx] = -1
                conf_j = int(np.argmax(off_row))
                if off_row[conf_j] > 0:
                    ax.add_patch(
                        patches.Rectangle(
                            (conf_j - 0.48, worst_idx - 0.48),
                            0.96,
                            0.96,
                            fill=False,
                            edgecolor="#dc2626",
                            linestyle="--",
                            linewidth=2.2,
                        )
                    )
                legend_handles.append(
                    patches.Patch(
                        facecolor="none",
                        edgecolor="#dc2626",
                        linewidth=2.4,
                        label=f"Nhầm nhiều nhất: {label_list[worst_idx]} ({err_vals[worst_idx]} lỗi)",
                    )
                )

    full_title = title if not subtitle_parts else f"{title}\n" + "  |  ".join(subtitle_parts)
    ax.set_title(full_title, fontsize=11.5 if not is_large else 13, fontweight="bold", pad=22, color="#0f172a")

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=2,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            fontsize=9.5,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_em_curves(
    histories: Mapping[str, Sequence[float]],
    title: str,
    save_path: str | Path,
    max_legend: int = 10,
) -> None:
    """Plot HMM Baum-Welch (EM) log-likelihood convergence curves."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    n_series = len(histories)
    for idx, (label, values) in enumerate(histories.items()):
        arr = np.asarray(list(values), dtype=np.float64)
        if arr.size == 0:
            continue
        iters = np.arange(1, arr.size + 1)
        if n_series <= max_legend:
            color = _PALETTE[idx % len(_PALETTE)]
            ax.plot(iters, arr, linewidth=2.0, marker="o", markersize=3.5, color=color, label=label)
        else:
            ax.plot(iters, arr, linewidth=1.0, alpha=0.55)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    ax.set_xlabel("Vòng lặp EM (Iteration)", fontsize=10, color="#1e293b")
    ax.set_ylabel("Log-Likelihood trên tập huấn luyện", fontsize=10, color="#1e293b")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")

    if 0 < n_series <= max_legend:
        ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
    elif n_series > max_legend:
        ax.text(
            0.98,
            0.05,
            f"Hiển thị {n_series} đường hội tụ EM (52 mô hình từ lệnh)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1"},
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_viterbi_samples(
    samples_info: Sequence[dict[str, Any]],
    title: str,
    save_path: str | Path,
) -> None:
    """Plot decoded Viterbi state sequences for up to 5 representative utterances.

    Each item in ``samples_info`` must contain:
    ``file``, ``truth``, ``prediction``, ``logprob``, ``states``, ``n_states``,
    and optional ``energy`` (1D array of length ``len(states)``).
    """
    if not samples_info:
        return

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    k = len(samples_info)
    fig, axes = plt.subplots(k, 1, figsize=(10.5, max(3.2, 2.35 * k)), dpi=180)
    fig.patch.set_facecolor("white")
    axes_arr = np.atleast_1d(axes)

    for ax, item in zip(axes_arr, samples_info):
        ax.set_facecolor("white")
        states = np.asarray(item["states"], dtype=int)
        n_states = int(item["n_states"])
        frames = np.arange(states.size)

        energy = item.get("energy")
        if energy is not None and len(energy) == states.size:
            env = np.asarray(energy, dtype=np.float64)
            span = float(env.max() - env.min())
            env_scaled = (env - env.min()) / max(span, 1e-12) * max(1, n_states - 1)
            ax.fill_between(
                frames,
                0,
                env_scaled,
                color="#cbd5e1",
                alpha=0.55,
                label="Năng lượng MFCC chuẩn hóa",
            )

        ax.step(
            frames,
            states,
            where="mid",
            color="#2563eb",
            linewidth=2.1,
            label="Chuỗi trạng thái Viterbi",
        )
        ax.set_xlim(0, max(1, states.size - 1))
        ax.set_ylim(-0.35, max(0.35, n_states - 0.65))
        ax.set_yticks(list(range(n_states)))
        ax.set_ylabel("Trạng thái", fontsize=9, color="#1e293b")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94a3b8")

        truth = str(item.get("truth", "") or "")
        pred = str(item.get("prediction", ""))
        status = "ĐÚNG" if truth and truth == pred else ("SAI" if truth else "UNLABELED")
        status_color = "#15803d" if status == "ĐÚNG" else ("#b91c1c" if status == "SAI" else "#334155")
        ax.set_title(
            f"{item['file']}  |  Thực tế: {truth or '?'}  |  Dự đoán: {pred} ({status})  |  logP = {float(item['logprob']):.1f}",
            fontsize=9.5,
            fontweight="bold",
            color=status_color,
            pad=6,
        )

    axes_arr[-1].set_xlabel("Chỉ số khung (Frame index, hop = 10 ms)", fontsize=10, color="#1e293b")
    axes_arr[0].legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0f172a", y=0.995)

    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


_VOWEL_CLUSTER_COLORS: dict[str, str] = {
    "a": "#dc2626",
    "e": "#2563eb",
    "i": "#16a34a",
    "o": "#ea580c",
    "u": "#7c3aed",
}


def _canonical_vowel_key(label: str) -> str:
    return label.strip().strip("/").lower()


def plot_vad_segmentation(
    y_raw: np.ndarray,
    sr: int = 16000,
    ste: np.ndarray | None = None,
    active_range: tuple[int, int] = (0, 0),
    stable_range: tuple[int, int] = (0, 0),
    save_path: str | Path = "vad_segmentation_demo.png",
    threshold: float | None = None,
    title: str | None = None,
) -> None:
    """Plot raw waveform, active/stable-third regions, and normalized STE contour."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    signal = np.asarray(y_raw, dtype=np.float64).ravel()
    t_wave = np.arange(signal.size, dtype=np.float64) / float(sr)

    if ste is None:
        win_len = max(1, int(round(sr * 0.025)))
        hop_len = max(1, int(round(sr * 0.010)))
        if signal.size >= win_len:
            frames = np.lib.stride_tricks.sliding_window_view(signal, win_len)[::hop_len]
            raw_ste = np.mean(frames ** 2, axis=1)
            max_ste = float(np.max(raw_ste)) if raw_ste.size > 0 else 0.0
            ste_arr = raw_ste / max_ste if max_ste > 1e-12 else np.zeros_like(raw_ste)
        else:
            ste_arr = np.zeros(1, dtype=np.float64)
    else:
        ste_arr = np.asarray(ste, dtype=np.float64).ravel()

    win_len = max(1, int(round(sr * 0.025)))
    hop_len = max(1, int(round(sr * 0.010)))
    t_ste = (np.arange(ste_arr.size, dtype=np.float64) * hop_len + win_len / 2.0) / float(sr)
    if t_wave.size > 0:
        t_ste = np.clip(t_ste, 0.0, t_wave[-1])

    if threshold is None:
        n_noise = max(1, min(5, ste_arr.size))
        noise_mean = float(np.mean(ste_arr[:n_noise]))
        noise_std = float(np.std(ste_arr[:n_noise]))
        thr = min(max(noise_mean + 3.0 * noise_std, 0.01), 0.15)
    else:
        thr = float(threshold)

    act_start, act_end = active_range[0] / float(sr), active_range[1] / float(sr)
    stb_start, stb_end = stable_range[0] / float(sr), stable_range[1] / float(sr)

    fig, (ax_wav, ax_ste) = plt.subplots(
        2, 1, figsize=(10.5, 6.2), dpi=200, sharex=True
    )
    fig.patch.set_facecolor("white")

    # Top subplot: Waveform + active & middle-third stable regions
    ax_wav.set_facecolor("white")
    ax_wav.plot(t_wave, signal, color="#1e293b", linewidth=0.8, label="Tín hiệu gốc")
    if act_end > act_start:
        ax_wav.axvspan(
            act_start,
            act_end,
            color="#94a3b8",
            alpha=0.25,
            label="Vùng tiếng nói hoạt động (VAD)",
        )
    if stb_end > stb_start:
        ax_wav.axvspan(
            stb_start,
            stb_end,
            color="#16a34a",
            alpha=0.35,
            label="Vùng ổn định 1/3 giữa",
        )
        ax_wav.axvline(stb_start, color="#15803d", linestyle="--", linewidth=1.4)
        ax_wav.axvline(stb_end, color="#15803d", linestyle="--", linewidth=1.4)

    ax_wav.set_ylabel("Biên độ sóng", fontsize=10, color="#1e293b")
    ax_wav.set_title(
        title or "Minh họa Phân đoạn Tiếng nói (VAD) & Trích xuất Vùng 1/3 Giữa Ổn định",
        fontsize=12,
        fontweight="bold",
        pad=10,
        color="#0f172a",
    )
    ax_wav.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax_wav.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.8,
    )

    # Bottom subplot: Normalized STE + speech detection threshold
    ax_ste.set_facecolor("white")
    ax_ste.plot(t_ste, ste_arr, color="#2563eb", linewidth=1.8, label="Năng lượng ngắn hạn chuẩn hóa (STE)")
    ax_ste.axhline(
        thr,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Ngưỡng phát hiện năng lượng (t_low = {thr:.3f})",
    )
    if act_end > act_start:
        ax_ste.axvspan(act_start, act_end, color="#94a3b8", alpha=0.18)
        ax_ste.axvline(act_start, color="#64748b", linestyle=":", linewidth=1.2)
        ax_ste.axvline(act_end, color="#64748b", linestyle=":", linewidth=1.2)

    ax_ste.set_xlabel("Thời gian (giây)", fontsize=10, color="#1e293b")
    ax_ste.set_ylabel("STE chuẩn hóa", fontsize=10, color="#1e293b")
    ax_ste.set_ylim(-0.04, 1.08)
    ax_ste.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax_ste.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.8,
    )

    if t_wave.size > 0:
        ax_ste.set_xlim(0.0, t_wave[-1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_2d_vowel_clusters(
    points_by_vowel: Mapping[str, np.ndarray],
    centers_by_vowel: Mapping[str, np.ndarray],
    dim_x: int,
    dim_y: int,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path,
) -> None:
    """Plot 2D distribution of 5 vowel classes with K-Means / mean centers as stars."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_points = sum(len(np.asarray(pts)) for pts in points_by_vowel.values())
    point_size = 12 if total_points > 500 else 28

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for vowel_label, pts in points_by_vowel.items():
        arr = np.asarray(pts, dtype=np.float64)
        if arr.size == 0:
            continue
        key = _canonical_vowel_key(vowel_label)
        color = _VOWEL_CLUSTER_COLORS.get(key, "#334155")
        display_lbl = f"/{key}/"
        ax.scatter(
            arr[:, dim_x],
            arr[:, dim_y],
            s=point_size,
            color=color,
            alpha=0.35,
            edgecolors="none",
            label=f"Mẫu {display_lbl}",
            zorder=2,
        )

    for vowel_label, centers in centers_by_vowel.items():
        c_arr = np.atleast_2d(np.asarray(centers, dtype=np.float64))
        if c_arr.size == 0:
            continue
        key = _canonical_vowel_key(vowel_label)
        color = _VOWEL_CLUSTER_COLORS.get(key, "#334155")
        display_lbl = f"/{key}/"
        ax.scatter(
            c_arr[:, dim_x],
            c_arr[:, dim_y],
            marker="*",
            s=200,
            color=color,
            edgecolors="black",
            linewidths=1.0,
            label=f"Tâm {display_lbl}",
            zorder=5,
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    ax.set_xlabel(xlabel, fontsize=10, color="#1e293b")
    ax.set_ylabel(ylabel, fontsize=10, color="#1e293b")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
