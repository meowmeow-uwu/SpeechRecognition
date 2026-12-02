"""Dataset loader for Vietnamese vowel recordings (BT1 - BT3)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import librosa
import numpy as np

VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u")
VOWEL_TO_LABEL: dict[str, int] = {vowel: idx for idx, vowel in enumerate(VOWELS)}


@dataclass
class VowelSample:
    """Container for a single vowel audio sample."""

    filepath: Path
    speaker_id: str
    vowel: str
    label: int
    signal: np.ndarray
    sr: int


def parse_vowel_from_filename(filename: str | Path) -> str:
    """Extract canonical vowel label (``a, e, i, o, u``) from a filename.

    Supports formats such as ``a.wav``, ``01_a.wav``, and ``spk01-a.wav``.
    """
    stem = Path(filename).stem.strip().lower()
    if stem in VOWELS:
        return stem

    tokens = [tok for tok in re.split(r"[_\-\s.]+", stem) if tok]
    for tok in reversed(tokens):
        if tok in VOWELS:
            return tok

    match = re.search(r"(?:^|[_\-\s\d])([aeiou])$", stem)
    if match:
        return match.group(1)

    raise ValueError(f"Cannot parse vowel label from filename: {filename!r}")


def load_vowel_dataset(
    root_dir: str | Path,
    target_sr: int = 16000,
) -> list[VowelSample]:
    """Recursively load vowel ``.wav`` files resampled to ``target_sr`` mono."""
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root_path}")

    wav_files = [
        path
        for path in sorted(root_path.rglob("*"))
        if path.is_file() and path.suffix.lower() == ".wav"
    ]

    samples: list[VowelSample] = []
    for wav_path in wav_files:
        vowel = parse_vowel_from_filename(wav_path.name)
        speaker_id = wav_path.parent.name if wav_path.parent != root_path else "unknown"
        signal, sr = librosa.load(str(wav_path), sr=target_sr, mono=True)
        samples.append(
            VowelSample(
                filepath=wav_path,
                speaker_id=speaker_id,
                vowel=vowel,
                label=VOWEL_TO_LABEL[vowel],
                signal=np.asarray(signal, dtype=np.float32),
                sr=int(sr),
            )
        )

    samples.sort(key=lambda s: (s.speaker_id, s.vowel, str(s.filepath)))
    return samples


def summarize_vowel_dataset(samples: list[VowelSample]) -> dict[str, object]:
    """Summarize speaker count, total files, and per-speaker vowel coverage."""
    speaker_vowels: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        speaker_vowels[sample.speaker_id].add(sample.vowel)

    incomplete_speakers = {
        spk: sorted(set(VOWELS) - vowels)
        for spk, vowels in sorted(speaker_vowels.items())
        if set(VOWELS) - vowels
    }

    return {
        "n_speakers": len(speaker_vowels),
        "n_files": len(samples),
        "incomplete_speakers": incomplete_speakers,
    }


if __name__ == "__main__":
    for split_name, split_dir in (
        ("Train", Path("data/NguyenAmHuanLuyen-16k")),
        ("Test", Path("data/NguyenAmKiemThu-16k")),
    ):
        if not split_dir.exists():
            print(f"[{split_name}] Directory missing: {split_dir}")
            continue
        loaded = load_vowel_dataset(split_dir, target_sr=16000)
        stats = summarize_vowel_dataset(loaded)
        print(
            f"[{split_name}] Speakers: {stats['n_speakers']}, "
            f"Files: {stats['n_files']}, "
            f"Incomplete speakers: {stats['incomplete_speakers']}"
        )
