"""
Stage 3: Speech-to-Text Transcription

- Uses OpenAI Whisper for transcription
- Transcribes each diarized segment individually
- Combines segments into a full diarized transcript
"""

import logging
import gc
import numpy as np
import torch
import whisper
import librosa
from pathlib import Path

logger = logging.getLogger(__name__)


class SpeechTranscriber:
    """Whisper-based speech-to-text transcription."""

    def __init__(self, model_name: str = "base", sample_rate: int = 16000, language: str | None = None):
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.language = language
        self._model = None

    def _load_model(self):
        """Load Whisper model (lazy loading)."""
        if self._model is None:
            # Check for available hardware acceleration
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                
            logger.info(f"Loading Whisper model: {self.model_name} on device: {device}")
            self._model = whisper.load_model(self.model_name, device=device)
            logger.info(f"Whisper model loaded on {device}")
        return self._model

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe an entire audio file."""
        model = self._load_model()
        opts = {"fp16": False}
        if self.language:
            opts["language"] = self.language
        result = model.transcribe(audio_path, **opts)
        return result["text"].strip()

    def transcribe_segment(self, audio: np.ndarray) -> str:
        """Transcribe a numpy audio segment."""
        model = self._load_model()
        # Whisper expects float32 audio at 16kHz
        audio = audio.astype(np.float32)
        opts = {"fp16": False}
        if self.language:
            opts["language"] = self.language
        result = model.transcribe(audio, **opts)
        return result["text"].strip()

    def transcribe_diarized(self, audio_path: str, segments: list[dict],
                            min_segment_duration: float = 0.5) -> list[dict]:
        """
        Transcribe each diarized segment individually.

        Args:
            audio_path: Path to the audio file
            segments: List of diarization segments [{"start", "end", "speaker"}, ...]
            min_segment_duration: Skip segments shorter than this (seconds)

        Returns:
            List of transcribed segments:
            [{"start", "end", "speaker", "text"}, ...]
        """
        logger.info(f"Transcribing {len(segments)} diarized segments")

        # Load the full audio once
        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)

        transcribed_segments = []
        for i, seg in enumerate(segments):
            duration = seg["end"] - seg["start"]
            if duration < min_segment_duration:
                logger.debug(f"Skipping segment {i} (too short: {duration:.2f}s)")
                continue

            # Extract segment audio
            start_sample = int(seg["start"] * sr)
            end_sample = int(seg["end"] * sr)
            segment_audio = audio[start_sample:end_sample]

            # Transcribe
            text = self.transcribe_segment(segment_audio)

            if text:  # Only add non-empty transcriptions
                transcribed_segments.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": seg["speaker"],
                    "text": text
                })

            if (i + 1) % 10 == 0:
                logger.info(f"Transcribed {i + 1}/{len(segments)} segments")

        logger.info(f"Transcribed {len(transcribed_segments)} segments "
                     f"(skipped {len(segments) - len(transcribed_segments)})")
        return transcribed_segments

    def merge_consecutive_segments(self, segments: list[dict],
                                    max_gap: float = 1.0) -> list[dict]:
        """
        Merge consecutive segments from the same speaker.

        Args:
            segments: Transcribed segments
            max_gap: Maximum gap (seconds) between segments to merge

        Returns:
            Merged segments
        """
        if not segments:
            return []

        merged = [segments[0].copy()]

        for seg in segments[1:]:
            prev = merged[-1]
            gap = seg["start"] - prev["end"]

            if seg["speaker"] == prev["speaker"] and gap <= max_gap:
                # Merge: extend previous segment
                prev["end"] = seg["end"]
                prev["text"] = prev["text"] + " " + seg["text"]
            else:
                merged.append(seg.copy())

        logger.info(f"Merged {len(segments)} segments → {len(merged)} segments")
        return merged

    def unload(self):
        """Explicitly free the Whisper model from memory."""
        if self._model is not None:
            logger.info("Unloading Whisper model to free RAM...")
            del self._model
            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            logger.info("✓ Whisper model unloaded")
