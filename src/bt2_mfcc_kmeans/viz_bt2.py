"""Generate Task 2.3 (2D MFCC-13 & K-Means clusters scatter) visualization."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.bt2_mfcc_kmeans.kmeans_matcher import KMeansVowelMatcher
from src.core.dataset_vowels import VOWELS, load_vowel_dataset
from src.core.features import extract_mfcc_frames
from src.core.plotting import plot_2d_vowel_clusters
from src.core.vad import extract_speech_segment, get_stable_region


def generate_mfcc_2d_scatter(
    train_dir: Path = Path("data/NguyenAmHuanLuyen-16k"),
    best_k: int = 2,
    save_path: Path = Path("outputs/bt2/scatter_2d_bt2_mfcc.png"),
) -> None:
    """Plot stable-region MFCC-13 frames and K-Means centers projected onto (c1, c2)."""
    train_samples = load_vowel_dataset(train_dir, target_sr=16000)

    matcher = KMeansVowelMatcher(k=best_k, n_mfcc=13, sr=16000, random_state=42, n_init=10)
    matcher.fit(train_samples)

    grouped_frames: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in train_samples:
        y_act, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stb = get_stable_region(y_act)
        grouped_frames[sample.vowel].append(
            extract_mfcc_frames(y_stb, sr=sample.sr, n_mfcc=13)
        )

    points_by_vowel = {v: np.vstack(grouped_frames[v]) for v in VOWELS}
    total_frames = sum(len(pts) for pts in points_by_vowel.values())

    plot_2d_vowel_clusters(
        points_by_vowel=points_by_vowel,
        centers_by_vowel=matcher.prototypes_,
        dim_x=1,
        dim_y=2,
        xlabel="Hệ số MFCC c₁",
        ylabel="Hệ số MFCC c₂",
        title=f"Phân bố 2D MFCC (c₁, c₂) & Tâm cụm K-Means (K = {best_k}, {total_frames} khung)",
        save_path=save_path,
    )


def main() -> None:
    generate_mfcc_2d_scatter()
    print("[BT2-Viz] Saved scatter_2d_bt2_mfcc.png")


if __name__ == "__main__":
    main()
