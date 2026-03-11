"""
=============================================================
  Audio-to-Text Summarization Pipeline
  Memory-Safe Phased Architecture for 8GB RAM
=============================================================

Pipeline runs in 3 sequential phases to avoid loading all models at once:
  Phase 1: Preprocess + Diarize  → unload Pyannote  (~1.5GB freed)
  Phase 2: Transcribe            → unload Whisper   (~2.8GB freed)
  Phase 3: Translate + Summarize → uses Ollama (external process)

Intermediate results are cached as pickle files in data/cache/
so the pipeline can resume from where it left off if interrupted.

Usage:
    python pipeline.py                          # Process data/raw_audio/
    python pipeline.py /path/to/audio/folder    # Process any folder
"""

import sys
import gc
import json
import pickle
import logging
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.preprocessor import AudioPreprocessor
from src.diarizer import SpeakerDiarizer
from src.transcriber import SpeechTranscriber
from src.role_assigner import RoleAssigner
from src.summarizer import OllamaSummarizer
from src.evaluator import Evaluator

# ─── Logging setup ───────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def get_audio_files(input_dir: Path) -> list[Path]:
    """Get sorted list of audio files from a directory."""
    files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in AUDIO_EXTENSIONS and f.is_file()
    ])
    return files


def save_pickle(data, path: Path):
    """Save data to a pickle file."""
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path: Path):
    """Load data from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ═══════════════════════════════════════════════════════════════
#  PHASE 1: Preprocess & Diarize
# ═══════════════════════════════════════════════════════════════

def phase1_preprocess_and_diarize(audio_files: list[Path]) -> int:
    """
    Preprocess audio and run speaker diarization.
    Saves segments to cache/{stem}_segments.pkl
    Returns number of files processed.
    """
    logger.info("=" * 60)
    logger.info("  PHASE 1: Preprocess + Speaker Diarization")
    logger.info("=" * 60)

    preprocessor = AudioPreprocessor(sample_rate=config.SAMPLE_RATE)
    diarizer = SpeakerDiarizer(
        pipeline_name=config.DIARIZATION_PIPELINE,
        hf_token=config.HF_TOKEN,
        num_speakers=config.NUM_SPEAKERS
    )

    processed = 0
    for audio_file in tqdm(audio_files, desc="Phase 1 — Diarizing"):
        file_stem = audio_file.stem
        cache_path = config.CACHE_DIR / f"{file_stem}_segments.pkl"

        # Skip if already cached
        if cache_path.exists():
            logger.info(f"  ⏭ Skipping {audio_file.name} (cached)")
            processed += 1
            continue

        try:
            # Preprocess
            cleaned_path = config.CLEANED_AUDIO_DIR / f"{file_stem}.wav"
            if not cleaned_path.exists():
                preprocessor.process_file(str(audio_file), str(cleaned_path))

            # Diarize
            segments = diarizer.diarize(str(cleaned_path))
            speaker_stats = diarizer.get_speaker_stats(segments)

            # Save to pickle
            save_pickle({
                "segments": segments,
                "speaker_stats": speaker_stats
            }, cache_path)
            logger.info(f"  ✓ {audio_file.name} → {len(segments)} segments → cached")
            processed += 1

        except Exception as e:
            logger.error(f"  ✗ Failed {audio_file.name}: {e}")
            continue

    # Explicitly unload Pyannote to free ~1.5GB
    diarizer.unload()
    del preprocessor, diarizer
    gc.collect()

    logger.info(f"Phase 1 complete: {processed}/{len(audio_files)} files diarized\n")
    return processed


# ═══════════════════════════════════════════════════════════════
#  PHASE 2: Transcribe
# ═══════════════════════════════════════════════════════════════

def phase2_transcribe(audio_files: list[Path]) -> int:
    """
    Transcribe all diarized segments using Whisper.
    Reads from cache/{stem}_segments.pkl
    Saves to cache/{stem}_transcript.pkl and data/transcripts/
    Returns number of files processed.
    """
    logger.info("=" * 60)
    logger.info("  PHASE 2: Whisper Transcription")
    logger.info("=" * 60)

    transcriber = SpeechTranscriber(
        model_name=config.WHISPER_MODEL,
        sample_rate=config.SAMPLE_RATE,
        language=config.WHISPER_LANGUAGE
    )
    role_assigner = RoleAssigner()

    processed = 0
    for audio_file in tqdm(audio_files, desc="Phase 2 — Transcribing"):
        file_stem = audio_file.stem
        seg_cache = config.CACHE_DIR / f"{file_stem}_segments.pkl"
        trans_cache = config.CACHE_DIR / f"{file_stem}_transcript.pkl"

        # Skip if already transcribed
        if trans_cache.exists():
            logger.info(f"  ⏭ Skipping {audio_file.name} (transcript cached)")
            processed += 1
            continue

        # Need diarization data
        if not seg_cache.exists():
            logger.warning(f"  ⏭ Skipping {audio_file.name} (no diarization cache)")
            continue

        try:
            diarization_data = load_pickle(seg_cache)
            segments = diarization_data["segments"]
            speaker_stats = diarization_data["speaker_stats"]

            # Transcribe
            cleaned_path = config.CLEANED_AUDIO_DIR / f"{file_stem}.wav"
            transcribed = transcriber.transcribe_diarized(str(cleaned_path), segments)
            transcribed = transcriber.merge_consecutive_segments(transcribed)

            # Assign roles
            role_map = role_assigner.assign_roles(transcribed, speaker_stats)
            role_segments = role_assigner.apply_roles(transcribed, role_map)

            # Format transcripts
            transcript_text = role_assigner.format_transcript(role_segments)
            transcript_simple = role_assigner.format_transcript_simple(role_segments)

            # Save transcript text file
            transcript_path = config.TRANSCRIPTS_DIR / f"{file_stem}_transcript.txt"
            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(transcript_text)

            # Cache the transcript for Phase 3
            save_pickle({
                "transcript_simple": transcript_simple,
                "transcript_text": transcript_text,
                "role_segments": role_segments
            }, trans_cache)

            logger.info(f"  ✓ {audio_file.name} → transcribed + roles assigned → cached")
            processed += 1

        except Exception as e:
            logger.error(f"  ✗ Failed {audio_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Explicitly unload Whisper to free ~2.8GB
    transcriber.unload()
    del transcriber, role_assigner
    gc.collect()

    logger.info(f"Phase 2 complete: {processed}/{len(audio_files)} files transcribed\n")
    return processed


# ═══════════════════════════════════════════════════════════════
#  PHASE 3: Translate + Summarize
# ═══════════════════════════════════════════════════════════════

def phase3_translate_and_summarize(audio_files: list[Path], models: list[str] = ["gemma3:1b"]) -> dict:
    """
    Translate transcripts to English and summarize via Ollama for multiple models.
    Reads from cache/{stem}_transcript.pkl
    Saves to data/translated_transcripts/ and data/summaries/
    Returns dict of {model_name: {filename: summary}} for evaluation.
    """
    logger.info("=" * 60)
    logger.info(f"  PHASE 3: Translate + Summarize ({', '.join(models)})")
    logger.info("=" * 60)

    generated_summaries_by_model = {m: {} for m in models}

    for audio_file in tqdm(audio_files, desc="Phase 3 — Summarizing"):
        file_stem = audio_file.stem
        trans_cache = config.CACHE_DIR / f"{file_stem}_transcript.pkl"

        # Need transcript data
        if not trans_cache.exists():
            logger.warning(f"  ⏭ Skipping {audio_file.name} (no transcript cache)")
            continue

        try:
            transcript_data = load_pickle(trans_cache)
            transcript_simple = transcript_data["transcript_simple"]
        except Exception as e:
            logger.error(f"  ✗ Failed loading {audio_file.name}: {e}")
            continue

        for model_name in models:
            # Create a safe filename for the model
            safe_model_name = model_name.replace(":", "_")
            summary_path = config.SUMMARIES_DIR / f"{file_stem}_{safe_model_name}_summary.txt"

            # Skip if already summarized
            if summary_path.exists():
                logger.info(f"  ⏭ Skipping {audio_file.name} for {model_name} (summary exists)")
                # Load existing summary for evaluation
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary_text = f.read()
                    generated_summaries_by_model[model_name][file_stem] = summary_text
                    generated_summaries_by_model[model_name][audio_file.name] = summary_text
                continue

            try:
                summarizer = OllamaSummarizer(model_name=model_name)
                # Translate + Summarize
                summary_result = summarizer.summarize(transcript_simple)

                # Save summary
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write(summary_result["full_response"])

                # Save translated transcript (only need to do it once, but over-writing is fine)
                translated_path = config.TRANSLATED_DIR / f"{file_stem}_translated.txt"
                with open(translated_path, "w", encoding="utf-8") as f:
                    f.write(summary_result["translated"])

                logger.info(f"  ✓ {audio_file.name} → translated + summarized with {model_name}")

                generated_summaries_by_model[model_name][file_stem] = summary_result["abstractive"]
                generated_summaries_by_model[model_name][audio_file.name] = summary_result["abstractive"]

            except Exception as e:
                logger.error(f"  ✗ Failed {audio_file.name} with {model_name}: {e}")
                import traceback
                traceback.print_exc()
                continue

    logger.info(f"Phase 3 complete\n")
    return generated_summaries_by_model


# ═══════════════════════════════════════════════════════════════
#  EVALUATION
# ═══════════════════════════════════════════════════════════════

def run_evaluation(generated_summaries: dict, model_name: str = "default"):
    """Run ROUGE evaluation against ground truth if available."""
    if not config.GT_SUMMARY_FILE.exists() or not generated_summaries:
        if not config.GT_SUMMARY_FILE.exists():
            logger.warning(f"Ground truth file not found: {config.GT_SUMMARY_FILE}")
        logger.info(f"Generated summaries for {len(generated_summaries) // 2} files")
        return

    logger.info("=" * 60)
    logger.info(f"  EVALUATION: Comparing with ground truth ({model_name})")
    logger.info("=" * 60)

    try:
        evaluator = Evaluator()
        results_df = evaluator.evaluate_all(
            generated_summaries=generated_summaries,
            gt_file=str(config.GT_SUMMARY_FILE),
            filename_col=config.GT_FILENAME_COL,
            summary_col=config.GT_SUMMARY_COL
        )
        safe_model_name = model_name.replace(":", "_")
        results_path = config.RESULTS_DIR / f"evaluation_results_{safe_model_name}.csv"
        results_df.to_csv(results_path, index=False)
        logger.info(f"Results saved: {results_path}")
        print("\n" + results_df.to_string(index=False))
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        logger.info("Check that gt_summary.csv has 'rec_id' and 'gt_summary' columns.")


# ═══════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_pipeline(input_dir: Path = None):
    """Run the full phased pipeline."""

    # Determine input directory
    if input_dir is None:
        input_dir = config.RAW_AUDIO_DIR

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return

    # Validate API keys
    if not config.HF_TOKEN:
        logger.error("HF_TOKEN is not set! Update config.py or set env variable.")
        return

    audio_files = get_audio_files(input_dir)
    if not audio_files:
        logger.error(f"No audio files found in {input_dir}")
        return

    logger.info("=" * 60)
    logger.info("  AUDIO-TO-TEXT SUMMARIZATION PIPELINE")
    logger.info(f"  Input: {input_dir}")
    logger.info(f"  Files: {len(audio_files)}")
    logger.info(f"  Mode:  Phased (memory-safe for 8GB RAM)")
    logger.info("=" * 60)

    # Run 3 phases sequentially
    phase1_preprocess_and_diarize(audio_files)
    phase2_transcribe(audio_files)
    
    models_to_test = ["gemma3:1b", "qwen2.5:1.5b"]
    generated_summaries_by_model = phase3_translate_and_summarize(audio_files, models=models_to_test)

    # Evaluation
    for model_name, summaries in generated_summaries_by_model.items():
        if summaries:
            run_evaluation(summaries, model_name)

    # Final report
    logger.info("=" * 60)
    logger.info("  PIPELINE COMPLETE!")
    logger.info(f"  Transcripts:   {config.TRANSCRIPTS_DIR}")
    logger.info(f"  Translations:  {config.TRANSLATED_DIR}")
    logger.info(f"  Summaries:     {config.SUMMARIES_DIR}")
    logger.info(f"  Cache:         {config.CACHE_DIR}")
    logger.info("=" * 60)


if __name__ == "__main__":
    # Accept optional folder path argument
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        if not folder.is_absolute():
            folder = Path.cwd() / folder
        run_pipeline(folder)
    else:
        run_pipeline()
