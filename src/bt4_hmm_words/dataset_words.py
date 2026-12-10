"""Dataset loader and label parser for BT4 52-word Vietnamese command recordings."""

from __future__ import annotations

import csv
import io
import re
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


WORD_CODES: tuple[str, ...] = tuple(f"VC{i:02d}" for i in range(1, 53))
WORD_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(WORD_CODES)}
BT4_OLD_2017: frozenset[str] = frozenset("ABCDEFHLPT")
BT4_NEW_2024: frozenset[str] = frozenset("GIJKMNOQRS")


@dataclass
class WordSample:
    """Container for a single BT4 isolated-word audio sample."""

    filepath: Path
    rel_path: str
    speaker_id: str
    word_code: str
    word_name: str
    signal: np.ndarray
    sr: int


def load_word_names(docx_path: str | Path | None = None) -> dict[str, str]:
    """Parse VC01..VC52 Vietnamese word labels from TextLabels.docx using stdlib XML."""
    if docx_path is None:
        return {}
    path = Path(docx_path)
    if not path.exists():
        return {}

    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        lines = [
            "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
            for p in root.findall(".//w:p", ns)
        ]
        lines = [line for line in lines if line]
    except Exception:
        return {}

    mapping: dict[str, str] = {}
    i = 0
    while i + 1 < len(lines):
        m = re.fullmatch(r"VC0*(\d{1,2})", lines[i], flags=re.IGNORECASE)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= 52:
                code = f"VC{idx:02d}"
                if not re.fullmatch(r"VC0*\d{1,2}", lines[i + 1], flags=re.IGNORECASE):
                    mapping[code] = lines[i + 1]
                    i += 2
                    continue
        i += 1
    return mapping


def read_pcm16_wav(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read 16kHz mono PCM16 bit-faithfully; fallback to librosa for non-standard WAVs."""
    raw = path.read_bytes()
    try:
        with wave.open(io.BytesIO(raw)) as wf:
            if (
                wf.getframerate() == target_sr
                and wf.getsampwidth() == 2
                and wf.getnchannels() == 1
                and wf.getcomptype() == "NONE"
            ):
                buf = wf.readframes(wf.getnframes())
                if buf and len(buf) == 2 * wf.getnframes():
                    sig = np.frombuffer(buf, dtype="<i2").astype(np.float64) / 32768.0
                    return sig, target_sr
    except wave.Error:
        pass

    sig, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return np.asarray(sig, dtype=np.float64), int(sr)


def parse_word_code(
    token: str,
    aliases: dict[str, str] | None = None,
) -> str:
    """Normalize a filename token or label string into canonical VC01..VC52 (or '')."""
    clean = token.strip()
    if not clean:
        return ""
    m = re.fullmatch(r"(?:VC)?0*(\d{1,2})", clean, flags=re.IGNORECASE)
    if m:
        idx = int(m.group(1))
        if 1 <= idx <= 52:
            return f"VC{idx:02d}"
    if aliases:
        hit = aliases.get(clean.casefold())
        if hit:
            return hit
    return ""


def _infer_speaker_and_token(wav_path: Path, root_path: Path) -> tuple[str, str]:
    nested = wav_path.parent != root_path
    stem = wav_path.stem.strip()
    if nested:
        speaker = wav_path.parent.name
        if stem.startswith(speaker):
            token = stem[len(speaker) :].lstrip("_- ")
        elif "_" in stem:
            token = stem.partition("_")[2]
        else:
            token = stem
    else:
        if "_" in stem:
            speaker, _, token = stem.partition("_")
        else:
            m_flat = re.fullmatch(r"([A-Za-z]+)(\d{1,2})", stem)
            if m_flat and m_flat.group(1).upper() != "VC":
                speaker, token = m_flat.group(1), m_flat.group(2)
            else:
                speaker, token = "", stem
    return speaker, token


def load_bt4_dataset(
    root_dir: str | Path,
    target_sr: int = 16000,
    labels_csv: str | Path | None = None,
    docx_path: str | Path | None = None,
    require_labels: bool = False,
) -> tuple[list[WordSample], dict[str, str]]:
    """Recursively load BT4 WAV files (nested <Spk>/ or flat *.wav)."""
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"BT4 directory not found: {root_path}")

    if docx_path is None:
        candidate = root_path / "TextLabels.docx"
        if candidate.exists():
            docx_path = candidate
    word_names = load_word_names(docx_path)
    aliases = {name.casefold(): code for code, name in word_names.items() if name}

    external_labels: dict[str, str] = {}
    if labels_csv is not None:
        with Path(labels_csv).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                file_key = row.get("file", "").strip().replace("\\", "/")
                lbl_val = row.get("label", "").strip()
                if file_key:
                    external_labels[file_key] = lbl_val

    wav_files = sorted(
        p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise ValueError(f"No WAV files found under {root_path}")

    samples: list[WordSample] = []
    for wav_path in wav_files:
        rel_path = wav_path.relative_to(root_path).as_posix()
        speaker, token = _infer_speaker_and_token(wav_path, root_path)
        if rel_path in external_labels:
            token = external_labels[rel_path]
        elif wav_path.name in external_labels:
            token = external_labels[wav_path.name]

        code = parse_word_code(token, aliases=aliases)
        if require_labels and code not in WORD_TO_IDX:
            raise ValueError(f"Cannot parse valid VC01..VC52 label for {rel_path!r} (token={token!r})")

        sig, sr = read_pcm16_wav(wav_path, target_sr=target_sr)
        samples.append(
            WordSample(
                filepath=wav_path,
                rel_path=rel_path,
                speaker_id=speaker,
                word_code=code,
                word_name=word_names.get(code, ""),
                signal=sig,
                sr=sr,
            )
        )

    samples.sort(key=lambda s: (s.speaker_id, s.word_code, s.rel_path))
    return samples, word_names
