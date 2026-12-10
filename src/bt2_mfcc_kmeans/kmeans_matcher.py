"""K-Means and Baseline (K=1) vowel matcher using MFCC-13 stable-region features."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

from src.core.dataset_vowels import VOWELS, VowelSample
from src.core.features import extract_mfcc_frames, extract_mfcc_vector
from src.core.vad import extract_speech_segment, get_stable_region


class KMeansVowelMatcher:
    """Nearest-prototype vowel classifier using MFCC-13 mean (K=1) or K-Means (K>=2)."""

    def __init__(
        self,
        k: int = 1,
        n_mfcc: int = 13,
        sr: int = 16000,
        random_state: int = 42,
        n_init: int = 10,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        self.k = k
        self.n_mfcc = n_mfcc
        self.sr = sr
        self.random_state = random_state
        self.n_init = n_init
        self.prototypes_: dict[str, np.ndarray] = {}

    def fit(self, train_samples: list[VowelSample]) -> KMeansVowelMatcher:
        """Build K cluster centers (or 1 mean vector for K=1) per vowel."""
        grouped_frames: dict[str, list[np.ndarray]] = defaultdict(list)
        grouped_means: dict[str, list[np.ndarray]] = defaultdict(list)

        for sample in train_samples:
            y_active, _ = extract_speech_segment(sample.signal, sr=sample.sr)
            y_stable = get_stable_region(y_active)
            frames = extract_mfcc_frames(y_stable, sr=sample.sr, n_mfcc=self.n_mfcc)
            grouped_frames[sample.vowel].append(frames)
            grouped_means[sample.vowel].append(np.mean(frames, axis=0))

        self.prototypes_ = {}
        for vowel in VOWELS:
            if not grouped_frames[vowel]:
                continue
            if self.k == 1:
                mean_vec = np.mean(grouped_means[vowel], axis=0)
                self.prototypes_[vowel] = mean_vec[np.newaxis, :]
            else:
                all_frames = np.vstack(grouped_frames[vowel])
                n_clusters = min(self.k, len(all_frames))
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=self.random_state,
                    n_init=self.n_init,
                )
                kmeans.fit(all_frames)
                self.prototypes_[vowel] = np.asarray(
                    kmeans.cluster_centers_, dtype=np.float64
                )

        return self

    def predict_vector(self, vec: np.ndarray) -> str:
        """Assign the vowel label of the closest prototype by Euclidean distance."""
        if not self.prototypes_:
            raise RuntimeError("Matcher must be fitted before calling predict_vector.")

        best_vowel = ""
        best_dist = float("inf")
        for vowel, centers in self.prototypes_.items():
            dists = np.linalg.norm(centers - vec[np.newaxis, :], axis=1)
            min_dist = float(np.min(dists))
            if min_dist < best_dist:
                best_dist = min_dist
                best_vowel = vowel
        return best_vowel

    def predict_sample(self, sample: VowelSample) -> str:
        """Extract mean MFCC-13 from a test sample's stable region and predict its vowel."""
        y_active, _ = extract_speech_segment(sample.signal, sr=sample.sr)
        y_stable = get_stable_region(y_active)
        test_vec = extract_mfcc_vector(y_stable, sr=sample.sr, n_mfcc=self.n_mfcc)
        return self.predict_vector(test_vec)

    def get_single_prototypes(self) -> dict[str, np.ndarray]:
        """Return 1D prototype vector per vowel (for K=1 baseline visualization)."""
        return {
            vowel: centers[0]
            for vowel, centers in self.prototypes_.items()
            if centers.shape[0] >= 1
        }
