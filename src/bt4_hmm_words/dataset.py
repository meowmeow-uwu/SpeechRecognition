"""Đọc nhãn và kiểm tra bộ huấn luyện Bài 4 trước khi trích xuất MFCC."""

import csv
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
WORD_XML = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
LABEL_PATTERN = re.compile(r"VC\d{3}")
WAV_PATTERN = re.compile(r"([A-Z])(\d{2})", re.IGNORECASE)
TEST_NAME = re.compile(r"([A-Z]+)[_-]?(\d{1,2})", re.IGNORECASE)
TRAIN_SPEAKERS = set(ascii_uppercase[:20])
TRAIN_CODES = {f"VC{number:03d}" for number in range(1, 53)}


@dataclass(frozen=True)
class Recording:
    path: Path
    speaker: str
    label_id: str
    word: str


def read_labels(path: Path) -> dict[str, str]:
    """Đọc bảng gồm các cặp cột mã VC và từ tương ứng."""
    with ZipFile(path) as docx:
        root = ET.fromstring(docx.read("word/document.xml"))
    labels = {}
    for row in root.findall(".//w:tbl/w:tr", WORD_XML):
        cells = [
            "".join(node.text or "" for node in cell.findall(".//w:t", WORD_XML)).strip()
            for cell in row.findall("w:tc", WORD_XML)
        ]
        for index, code in enumerate(cells):
            if not LABEL_PATTERN.fullmatch(code):
                continue
            if index + 1 == len(cells) or not cells[index + 1] or code in labels:
                raise ValueError(f"Mã thiếu từ tương ứng hoặc bị trùng: {code}")
            labels[code] = cells[index + 1]
    if labels.keys() != TRAIN_CODES:
        raise ValueError(f"Bảng nhãn lệch dự kiến: thiếu {sorted(TRAIN_CODES - labels.keys())}, "
                         f"thừa {sorted(labels.keys() - TRAIN_CODES)}")
    return labels


def read_recordings(folder: Path, labels: dict[str, str]) -> list[Recording]:
    """Đọc cấu trúc như train/Q/Q36.wav và ánh xạ Q36 thành mã VC036."""
    recordings = []
    seen = set()
    for wav in sorted(folder.glob("*/*")):
        if not wav.is_file() or wav.suffix.lower() != ".wav":
            continue
        match = WAV_PATTERN.fullmatch(wav.stem)
        if not match or match[1].upper() != wav.parent.name.upper():
            raise ValueError(f"Tên file và mã thư mục người nói không khớp: {wav}")
        speaker, number = match[1].upper(), int(match[2])
        label_id = f"VC{number:03d}"
        if label_id not in labels or (speaker, label_id) in seen:
            raise ValueError(f"Mã từ lạ hoặc bản ghi trùng: {wav}")
        seen.add((speaker, label_id))
        with wave.open(str(wav), "rb") as audio:
            sample_rate = audio.getframerate()
            frames = audio.getnframes()
            if frames == 0 or (sample_rate, audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Cần audio 16 kHz mono PCM 16 bit có dữ liệu: {wav}")
            if len(audio.readframes(frames)) != frames * 2:
                raise ValueError(f"WAV thiếu dữ liệu PCM: {wav}")
        recordings.append(Recording(wav, speaker, label_id, labels[label_id]))
    if not recordings:
        raise ValueError(f"Không tìm thấy WAV theo cấu trúc người nói/file.wav trong {folder}")
    return recordings


def validate_training_set(recordings: list[Recording]) -> None:
    expected = {(speaker, code) for speaker in TRAIN_SPEAKERS for code in TRAIN_CODES}
    found = {(item.speaker, item.label_id) for item in recordings}
    if found != expected:
        raise ValueError(f"Bộ train chưa khớp đề: thiếu {sorted(expected - found)[:5]}, "
                         f"thừa {sorted(found - expected)[:5]}")


def read_test_recordings(folder: Path, labels: dict[str, str], labels_csv: Path | None = None):
    """Đọc thư mục test theo người nói hoặc thư mục WAV phẳng có tùy chọn nhãn CSV."""
    overrides = {}
    if labels_csv is not None:
        by_word = {word.casefold(): code for code, word in labels.items()}
        with labels_csv.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"file", "label"} <= set(reader.fieldnames):
                raise ValueError("Bảng nhãn kiểm thử cần hai cột file,label")
            for row in reader:
                value = row["label"].strip()
                code = by_word.get(value.casefold(), "")
                match = re.fullmatch(r"(?:VC)?0*(\d{1,2})", value, re.IGNORECASE)
                if match:
                    code = f"VC{int(match[1]):03d}"
                if code not in labels:
                    raise ValueError(f"Nhãn kiểm thử không hợp lệ: {value}")
                overrides[row["file"].strip().replace("\\", "/").casefold()] = code
    recordings = []
    for wav in sorted(folder.rglob("*")):
        if not wav.is_file() or wav.suffix.lower() != ".wav":
            continue
        relative = wav.relative_to(folder)
        match = TEST_NAME.fullmatch(wav.stem)
        nested = len(relative.parts) > 1
        speaker = wav.parent.name.upper() if nested else "-"
        number = None
        if match:
            number = int(match[2])
            if not nested and match[1].upper() != "VC":
                speaker = match[1].upper()
        elif nested and wav.stem.isdecimal():
            number = int(wav.stem)
        inferred = f"VC{number:03d}" if number is not None else ""
        label_id = overrides.get(relative.as_posix().casefold(),
                                 overrides.get(wav.name.casefold(), inferred if inferred in labels else ""))
        recordings.append(Recording(wav, speaker, label_id, labels.get(label_id, "")))
    if not recordings:
        raise ValueError(f"Không tìm thấy WAV trong {folder}")
    return recordings
