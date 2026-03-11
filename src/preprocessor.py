"""
Stage 1: Audio Preprocessing & Noise Reduction

- Loads audio files (any format) via librosa
- Resamples to 16kHz mono (Whisper requirement)
- Applies spectral gating noise reduction
- Normalizes amplitude
- Saves cleaned audio as .wav
"""

import logging
import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
from pathlib import Path
from tqdm import tqdm

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Preprocesses audio files: noise reduction, resampling, normalization."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def load_audio(self, file_path: str) -> tuple[np.ndarray, int]:
        """Load audio file and resample to target sample rate."""
        audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
        logger.info(f"Loaded '{Path(file_path).name}' | duration={len(audio)/sr:.1f}s | sr={sr}")
        return audio, sr

    def reduce_noise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply spectral gating noise reduction."""
        reduced = nr.reduce_noise(
            y=audio,
            sr=sr,
            prop_decrease=0.8,      # How much to reduce noise (0-1)
            n_fft=2048,
            hop_length=512,
        )
        logger.info("Noise reduction applied")
        return reduced

    def normalize(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio amplitude to [-1, 1] range."""
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak
        return audio

    def process_file(self, input_path: str, output_path: str) -> str:
        """Full preprocessing pipeline for a single audio file."""
        audio, sr = self.load_audio(input_path)
        audio = self.reduce_noise(audio, sr)
        audio = self.normalize(audio)
        sf.write(output_path, audio, sr)
        logger.info(f"Saved cleaned audio: {output_path}")
        return output_path

    def process_directory(self, input_dir: str, output_dir: str,
                          extensions: tuple = (".wav", ".mp3", ".flac", ".ogg", ".m4a")) -> list[str]:
        """Process all audio files in a directory."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_files = [f for f in input_dir.iterdir()
                       if f.suffix.lower() in extensions and f.is_file()]

        if not audio_files:
            logger.warning(f"No audio files found in {input_dir}")
            return []

        logger.info(f"Found {len(audio_files)} audio files to process")
        output_paths = []

        for audio_file in tqdm(audio_files, desc="Preprocessing"):
            output_path = output_dir / f"{audio_file.stem}.wav"
            try:
                self.process_file(str(audio_file), str(output_path))
                output_paths.append(str(output_path))
            except Exception as e:
                logger.error(f"Failed to process {audio_file.name}: {e}")

        logger.info(f"Successfully processed {len(output_paths)}/{len(audio_files)} files")
        return output_paths
