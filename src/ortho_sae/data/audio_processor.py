"""Audio loading, resampling, and segmentation utilities."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path,
    target_sr: int = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file, resample and convert to mono.

    Returns (waveform_numpy, sample_rate).
    """
    waveform, sr = librosa.load(str(path), sr=target_sr, mono=mono)

    return waveform, target_sr


def segment_audio(
    waveform: np.ndarray,
    sr: int,
    segment_duration_s: float = 12.0,
    min_duration_s: float = 3.0,
    overlap_s: float = 0.0,
) -> list[np.ndarray]:
    """Split a waveform into fixed-duration segments.

    Segments shorter than min_duration_s are discarded.
    """
    segment_samples = int(segment_duration_s * sr)
    overlap_samples = int(overlap_s * sr)
    min_samples = int(min_duration_s * sr)
    step = segment_samples - overlap_samples

    total_samples = len(waveform)
    segments = []

    for start in range(0, total_samples, step):
        end = start + segment_samples
        chunk = waveform[start:end]

        if len(chunk) >= min_samples:
            # Pad short final segments to segment_duration_s
            if len(chunk) < segment_samples:
                chunk = np.pad(chunk, (0, segment_samples - len(chunk)))
            segments.append(chunk)

    return segments


def compute_duration(path: str | Path) -> float:
    """Get audio file duration in seconds without loading the full file."""
    info = sf.info(str(path))
    return info.frames / info.samplerate


def find_audio_files(directory: str | Path, extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")) -> list[Path]:
    """Recursively find all audio files in a directory."""
    directory = Path(directory)
    files = []
    for ext in extensions:
        files.extend(directory.rglob(f"*{ext}"))
    return sorted(files)
