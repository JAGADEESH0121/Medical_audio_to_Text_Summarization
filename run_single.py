"""
Run the pipeline on a single audio file for quick testing.
Usage: python run_single.py [filename]
Example: python run_single.py 2051619.wav
"""
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
from src.preprocessor import AudioPreprocessor
from src.diarizer import SpeakerDiarizer
from src.transcriber import SpeechTranscriber
from src.role_assigner import RoleAssigner
from src.summarizer import OllamaSummarizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def run_single():
    # Accept filename from command line, or default to smallest file
    if len(sys.argv) > 1:
        filename = sys.argv[1]
        # Allow both "2051619" and "2051619.wav"
        if not filename.endswith(".wav"):
            filename += ".wav"
        audio_file = config.RAW_AUDIO_DIR / filename
    else:
        audio_file = config.RAW_AUDIO_DIR / "3729840.wav"

    if not audio_file.exists():
        logger.error(f"Audio file not found: {audio_file}")
        logger.info(f"Available files in {config.RAW_AUDIO_DIR}:")
        for f in sorted(config.RAW_AUDIO_DIR.iterdir()):
            if f.suffix == ".wav":
                logger.info(f"  → {f.name}")
        return

    file_stem = audio_file.stem
    logger.info(f"Processing: {audio_file.name}")

    # Validate API keys
    if not config.HF_TOKEN:
        logger.error("HF_TOKEN is not set!")
        return

    # Stage 1: Preprocess
    logger.info("▶ Stage 1: Preprocessing & noise reduction...")
    preprocessor = AudioPreprocessor(sample_rate=config.SAMPLE_RATE)
    cleaned_path = config.CLEANED_AUDIO_DIR / f"{file_stem}.wav"
    preprocessor.process_file(str(audio_file), str(cleaned_path))
    logger.info("✓ Stage 1 complete")

    # Stage 2: Speaker Diarization
    logger.info("▶ Stage 2: Speaker diarization...")
    diarizer = SpeakerDiarizer(
        pipeline_name=config.DIARIZATION_PIPELINE,
        hf_token=config.HF_TOKEN,
        num_speakers=config.NUM_SPEAKERS
    )
    segments = diarizer.diarize(str(cleaned_path))
    speaker_stats = diarizer.get_speaker_stats(segments)
    logger.info(f"✓ Stage 2 complete — {len(segments)} segments found")

    # Stage 3: Transcription
    logger.info("▶ Stage 3: Transcribing speech segments...")
    transcriber = SpeechTranscriber(
        model_name=config.WHISPER_MODEL,
        sample_rate=config.SAMPLE_RATE,
        language=config.WHISPER_LANGUAGE
    )
    transcribed = transcriber.transcribe_diarized(str(cleaned_path), segments)
    transcribed = transcriber.merge_consecutive_segments(transcribed)
    logger.info(f"✓ Stage 3 complete — {len(transcribed)} merged segments")

    # Stage 4: Role Assignment
    logger.info("▶ Stage 4: Assigning roles...")
    role_assigner = RoleAssigner()
    role_map = role_assigner.assign_roles(transcribed, speaker_stats)
    role_segments = role_assigner.apply_roles(transcribed, role_map)
    transcript_text = role_assigner.format_transcript(role_segments)
    transcript_simple = role_assigner.format_transcript_simple(role_segments)

    transcript_path = config.TRANSCRIPTS_DIR / f"{file_stem}_transcript.txt"
    with open(transcript_path, "w") as f:
        f.write(transcript_text)
    logger.info(f"✓ Stage 4 complete — Transcript saved: {transcript_path}")

    # Stage 5: Summarization
    logger.info("▶ Stage 5: Generating structured summary using fully local Ollama...")
    summarizer = OllamaSummarizer()
    summary_result = summarizer.summarize(transcript_simple)

    summary_path = config.SUMMARIES_DIR / f"{file_stem}_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_result["full_response"])
    logger.info(f"✓ Stage 5 complete — Summary saved: {summary_path}")

    # Save translation explicitly
    translated_path = config.TRANSLATED_DIR / f"{file_stem}_translated.txt"
    with open(translated_path, "w", encoding="utf-8") as f:
        f.write(summary_result["translated"])
    logger.info(f"✓ Translation saved: {translated_path}")



    # Print results
    print("\n" + "=" * 60)
    print("TRANSCRIPT (excerpt):")
    print("=" * 60)
    print(transcript_simple[:1000])
    print("\n" + "=" * 60)
    print("GENERATED SUMMARY:")
    print("=" * 60)
    print(summary_result["full_response"])
    print("=" * 60)
    print(f"\nAll outputs saved to:\n  Transcript: {transcript_path}\n  Summary: {summary_path}")


if __name__ == "__main__":
    run_single()
