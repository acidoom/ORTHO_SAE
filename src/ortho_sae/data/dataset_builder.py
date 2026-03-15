"""Dataset builder: download, process, segment, label, and split audio data."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, ClassLabel, Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from ortho_sae.config import DatasetConfig
from ortho_sae.data.audio_processor import (
    compute_duration,
    find_audio_files,
    load_audio,
    segment_audio,
)
from ortho_sae.utils.logging import get_logger

log = get_logger("data.builder")


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_robocall(raw_dir: Path) -> None:
    """Clone the FTC robocall audio dataset."""
    if (raw_dir / ".git").exists():
        log.info("Robocall dataset already downloaded at %s", raw_dir)
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Cloning robocall dataset to %s ...", raw_dir)
    subprocess.run(
        ["git", "clone", "--depth=1",
         "https://github.com/wspr-ncsu/robocall-audio-dataset.git",
         str(raw_dir)],
        check=True,
    )


def download_kaggle_dataset(dataset_id: str, raw_dir: Path) -> None:
    """Download a Kaggle dataset using the kaggle CLI."""
    if any(raw_dir.iterdir()) if raw_dir.exists() else False:
        log.info("Kaggle dataset already downloaded at %s", raw_dir)
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading Kaggle dataset %s to %s ...", dataset_id, raw_dir)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_id,
         "--unzip", "-p", str(raw_dir)],
        check=True,
    )


def download_librispeech(url: str, raw_dir: Path) -> None:
    """Download and extract LibriSpeech test-clean."""
    if raw_dir.exists() and any(raw_dir.rglob("*.flac")):
        log.info("LibriSpeech already downloaded at %s", raw_dir)
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / "test-clean.tar.gz"
    log.info("Downloading LibriSpeech test-clean to %s ...", raw_dir)
    subprocess.run(["wget", "-q", "-O", str(tar_path), url], check=True)
    subprocess.run(["tar", "xzf", str(tar_path), "-C", str(raw_dir)], check=True)
    tar_path.unlink()


def download_ravdess(raw_dir: Path) -> None:
    """Download RAVDESS from Zenodo."""
    if raw_dir.exists() and any(raw_dir.rglob("*.wav")):
        log.info("RAVDESS already downloaded at %s", raw_dir)
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading RAVDESS to %s ...", raw_dir)
    # RAVDESS speech files (Actor_01 through Actor_24)
    zip_url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
    zip_path = raw_dir / "ravdess.zip"
    subprocess.run(["wget", "-q", "-O", str(zip_path), zip_url], check=True)
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(raw_dir)], check=True)
    zip_path.unlink()


# ---------------------------------------------------------------------------
# RAVDESS emotion mapping
# ---------------------------------------------------------------------------

RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def get_ravdess_emotion(filename: str) -> str:
    """Extract emotion label from RAVDESS filename convention.

    Format: XX-XX-EE-XX-XX-XX-XX.wav where EE is the emotion code.
    """
    parts = Path(filename).stem.split("-")
    if len(parts) >= 3:
        return RAVDESS_EMOTION_MAP.get(parts[2], "unknown")
    return "unknown"


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def build_dataset(cfg: DatasetConfig) -> DatasetDict:
    """Build the full dataset from all configured sources.

    Returns a HuggingFace DatasetDict with train/val/test splits.
    """
    processed_dir = Path(cfg.output["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_audio_paths: list[str] = []
    all_labels: list[str] = []

    proc = cfg.processing

    # --- Download and process each source ---

    for source_name, source_cfg in cfg.sources.items():
        raw_dir = Path(source_cfg.raw_dir)

        # Download
        if source_name == "robocall":
            download_robocall(raw_dir)
        elif source_name == "emergency_911":
            download_kaggle_dataset(source_cfg.dataset_id, raw_dir)
        elif source_name == "librispeech":
            download_librispeech(source_cfg.url, raw_dir)
        elif source_name == "ravdess":
            download_ravdess(raw_dir)
        else:
            log.warning("Unknown source %s, skipping download", source_name)

        # Find audio files
        audio_files = find_audio_files(raw_dir)
        log.info("Found %d audio files in %s", len(audio_files), source_name)

        # Process each file
        for audio_path in audio_files:
            # Determine label
            if source_cfg.label_map:
                # RAVDESS: map emotion to category
                emotion = get_ravdess_emotion(audio_path.name)
                label = source_cfg.label_map.get(emotion)
                if label is None:
                    continue  # Skip emotions we don't use
            else:
                label = source_cfg.label

            # Load and segment
            try:
                waveform, sr = load_audio(
                    audio_path,
                    target_sr=proc.sample_rate,
                    mono=proc.mono,
                )
            except Exception as e:
                log.warning("Failed to load %s: %s", audio_path, e)
                continue

            duration = len(waveform) / sr
            if duration < proc.min_duration_s:
                continue

            segments = segment_audio(
                waveform,
                sr=sr,
                segment_duration_s=proc.segment_duration_s,
                min_duration_s=proc.min_duration_s,
            )

            # Save segments
            for i, seg in enumerate(segments):
                seg_name = f"{source_name}_{audio_path.stem}_{i:03d}.wav"
                seg_path = processed_dir / seg_name
                sf.write(str(seg_path), seg, sr)
                all_audio_paths.append(str(seg_path))
                all_labels.append(label)

    log.info(
        "Total segments: %d | Labels: %s",
        len(all_audio_paths),
        {l: all_labels.count(l) for l in set(all_labels)},
    )

    # --- Split ---
    label_names = sorted(set(all_labels))
    indices = list(range(len(all_audio_paths)))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=cfg.split.val + cfg.split.test,
        stratify=[all_labels[i] for i in indices],
        random_state=cfg.split.seed,
    )
    relative_test_size = cfg.split.test / (cfg.split.val + cfg.split.test)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_size,
        stratify=[all_labels[i] for i in temp_idx],
        random_state=cfg.split.seed,
    )

    def make_split(idxs: list[int]) -> Dataset:
        return Dataset.from_dict({
            "audio": [all_audio_paths[i] for i in idxs],
            "label": [all_labels[i] for i in idxs],
        }).cast_column("audio", Audio(sampling_rate=proc.sample_rate))

    ds = DatasetDict({
        "train": make_split(train_idx),
        "val": make_split(val_idx),
        "test": make_split(test_idx),
    })

    log.info("Dataset splits: %s", {k: len(v) for k, v in ds.items()})
    return ds
