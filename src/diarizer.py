"""
Stage 2: Speaker Diarization

- Uses pyannote.audio to detect who speaks when
- Configured for exactly 2 speakers
- Returns segments with speaker labels and timestamps
"""

import logging
import gc
import torch
from pathlib import Path
from pyannote.audio import Pipeline

logger = logging.getLogger(__name__)


class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio."""

    def __init__(self, pipeline_name: str, hf_token: str, num_speakers: int = 2):
        self.pipeline_name = pipeline_name
        self.hf_token = hf_token
        self.num_speakers = num_speakers
        self._pipeline = None

    def _load_pipeline(self):
        """Load the diarization pipeline (lazy loading)."""
        if self._pipeline is None:
            logger.info(f"Loading diarization pipeline: {self.pipeline_name}")
            self._pipeline = Pipeline.from_pretrained(
                self.pipeline_name,
                token=self.hf_token
            )
            # Use best available GPU
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
            self._pipeline = self._pipeline.to(device)
            logger.info(f"Pipeline loaded on device: {device}")
        return self._pipeline

    def diarize(self, audio_path: str) -> list[dict]:
        """
        Run speaker diarization on an audio file.

        Returns:
            List of segments: [{"start": float, "end": float, "speaker": str}, ...]
        """
        pipeline = self._load_pipeline()
        logger.info(f"Diarizing: {Path(audio_path).name}")

        diarization = pipeline(audio_path, num_speakers=self.num_speakers)

        # pyannote v4 returns DiarizeOutput wrapper; extract the Annotation
        if hasattr(diarization, 'speaker_diarization'):
            annotation = diarization.speaker_diarization
        else:
            annotation = diarization

        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })

        logger.info(f"Found {len(segments)} speech segments from "
                     f"{len(set(s['speaker'] for s in segments))} speakers")
        return segments

    def get_speaker_stats(self, segments: list[dict]) -> dict:
        """
        Compute speaking duration stats per speaker.

        Returns:
            Dict: {speaker_label: {"total_duration": float, "num_segments": int}}
        """
        stats = {}
        for seg in segments:
            spk = seg["speaker"]
            duration = seg["end"] - seg["start"]
            if spk not in stats:
                stats[spk] = {"total_duration": 0.0, "num_segments": 0}
            stats[spk]["total_duration"] += duration
            stats[spk]["num_segments"] += 1
        return stats

    def unload(self):
        """Explicitly free the diarization model from memory."""
        if self._pipeline is not None:
            logger.info("Unloading Pyannote diarization model to free RAM...")
            del self._pipeline
            self._pipeline = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            logger.info("✓ Pyannote model unloaded")
