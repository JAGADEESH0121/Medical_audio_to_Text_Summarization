import logging
import re
from pathlib import Path
from src.role_assigner import RoleAssigner
from src.summarizer import OllamaSummarizer
import config
import os

os.environ["HF_TOKEN"] = config.HF_TOKEN

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def test_roles_and_summary():
    transcript_path = Path("data/transcripts/3729840_transcript.txt")
    if not transcript_path.exists():
        logger.error(f"Transcript not found: {transcript_path}")
        return

    text = transcript_path.read_text(encoding="utf-8")
    
    # Parse existing transcript
    # Format: Health Advisor [0.7s - 1.6s]: हेलो नमस्कार जी
    pattern = r"^(Health Advisor|Local Resident) \[(\d+\.\d+)s - (\d+\.\d+)s\]:\s*(.*)$"
    
    segments = []
    speaker_stats = {}
    
    # Map back to raw speaker IDs
    speaker_map = {
        "Health Advisor": "SPEAKER_01",
        "Local Resident": "SPEAKER_00"
    }

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
            
        match = re.search(pattern, line)
        if match:
            role, start_str, end_str, content = match.groups()
            spk = speaker_map[role]
            start = float(start_str)
            end = float(end_str)
            
            segments.append({
                "speaker": spk,
                "start": start,
                "end": end,
                "text": content
            })
            
            dur = end - start
            if spk not in speaker_stats:
                speaker_stats[spk] = {"total_duration": 0.0, "num_segments": 0}
            speaker_stats[spk]["total_duration"] += dur
            speaker_stats[spk]["num_segments"] += 1

    logger.info(f"Loaded {len(segments)} segments from existing transcript.")
    logger.info("--- Testing Role Assigner ---")
    
    assigner = RoleAssigner()
    role_map = assigner.assign_roles(segments, speaker_stats)
    
    logger.info("\n--- Applying Roles ---")
    role_segments = assigner.apply_roles(segments, role_map)
    
    transcript_simple = assigner.format_transcript_simple(role_segments)
    
    logger.info("\n--- Testing OllamaSummarizer ---")
    summarizer = OllamaSummarizer()
    summary_result = summarizer.summarize(transcript_simple)
    
    print("\n" + "="*60)
    print("FINAL STRUCTURED SUMMARY (Ollama):")
    print("="*60)
    print(summary_result["abstractive"])
    print("="*60)
    
    # Overwrite summary
    summary_path = Path("data/summaries/3729840_summary.txt")
    summary_path.write_text(summary_result["abstractive"], encoding="utf-8")
    logger.info(f"Summary saved to {summary_path}")

if __name__ == "__main__":
    test_roles_and_summary()
