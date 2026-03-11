"""
Stage 4: Role Assignment — Keyword + Question-Based Classification

Assigns speaker roles (Health Advisor vs Local Resident) by analyzing:
1. Question patterns — Health Advisors ask more questions
2. Medical/advisory keywords — Health Advisors use advisory language
3. Symptom/complaint keywords — Local Residents describe symptoms
4. Speaking duration — as a tiebreaker
"""

import logging
import re

logger = logging.getLogger(__name__)

# Role labels
HEALTH_ADVISOR = "Health Advisor"
LOCAL_RESIDENT = "Local Resident"

# --- Hindi question words and patterns ---
QUESTION_PATTERNS = [
    r'\?',                    # Question mark
    r'क्या\b',               # kya (what)
    r'कैसे?\b',              # kaise (how)
    r'कहाँ\b',               # kahan (where)
    r'कब\b',                 # kab (when)
    r'कितन[ेीा]\b',          # kitne/kitni/kitna (how much/many)
    r'कौन\b',                # kaun (who)
    r'क्यों\b',              # kyon (why)
    r'किस\b',                # kis (which)
    r'कैद[ाी]\b',            # how
]

# Keywords that Health Advisors typically use (advisory/medical language)
ADVISOR_KEYWORDS = [
    # Medical terms
    'इलाज', 'दवाई', 'गोली', 'दवा', 'ट्रीटमेंट', 'treatment',
    'चेकअप', 'check', 'checkup', 'टेस्ट', 'test',
    # Health advice
    'एक्सरसाइज', 'exercise', 'योगा', 'yoga', 'व्यायाम',
    'एक्सर्साइस', 'एक्सर्साइज',
    # Health infrastructure
    'कैंप', 'camp', 'हेल्थ', 'health', 'सेंटर', 'center',
    'हॉस्पिटल', 'hospital', 'पीएचसी', 'PHC',
    'डॉक्टर', 'doctor', 'दोक्तोर',
    # Advisory phrases
    'करो', 'करना', 'चाहिए', 'रूटीन', 'routine',
    'खाना', 'खाते हो', 'ब्रेकफास्ट', 'breakfast',
    'आपको', 'आपकी', 'आपके',     # "your" (asking about patient)
    'बताओ', 'बताइए',             # "tell me"
    'दिखाओ', 'दिखा',             # "show"
    'अच्छा',                     # "achha" (acknowledgement)
    'फैमली', 'family', 'परिवार',
    'भाई', 'बहन',                # brother, sister (asking about family)
    'मम्मी', 'पापा', 'माता', 'पिता',
]

# Keywords that Local Residents (patients) typically use
PATIENT_KEYWORDS = [
    # Symptoms
    'दर्द', 'pain', 'दिक्कत', 'problem', 'तकलीफ',
    'बीमार', 'sick', 'बुखार', 'fever',
    # Body parts (describing symptoms)
    'कंदे', 'कंधे', 'shoulder', 'गर्दन', 'neck',
    'पेट', 'stomach', 'सिर', 'head', 'पीठ', 'back',
    # Personal actions/descriptions
    'मेरे', 'मेरा', 'मेरी', 'मुझे',   # "my/me"
    'हम', 'हमारे',                       # "we/our"
    'करवाया', 'करवाये',                  # "got done" (treatment)
    'रोटी', 'सब्जी', 'दाल', 'चावल',    # food items (answering diet questions)
    'दूध', 'लस्सी', 'चाय',              # beverages
    'जॉब', 'job', 'काम', 'work',        # describing daily routine
]


class RoleAssigner:
    """Assigns roles using keyword + question-based analysis."""

    def __init__(self, **kwargs):
        """Initialize RoleAssigner. Accepts kwargs for backward compatibility."""
        pass

    def _count_questions(self, text: str) -> int:
        """Count question patterns in text."""
        count = 0
        for pattern in QUESTION_PATTERNS:
            count += len(re.findall(pattern, text, re.IGNORECASE))
        return count

    def _count_keywords(self, text: str, keywords: list[str]) -> int:
        """Count how many keyword matches appear in text."""
        count = 0
        text_lower = text.lower()
        for kw in keywords:
            count += text_lower.count(kw.lower())
        return count

    def _compute_speaker_scores(self, segments: list[dict], speaker_stats: dict) -> dict:
        """
        Compute advisor/patient scores for each speaker.

        Returns:
            {speaker_label: {"advisor_score": float, "patient_score": float, "details": dict}}
        """
        speakers = list(speaker_stats.keys())

        # Aggregate text per speaker
        speaker_texts = {spk: [] for spk in speakers}
        for seg in segments:
            spk = seg.get("speaker", "Unknown")
            if spk in speaker_texts:
                speaker_texts[spk].append(seg.get("text", ""))

        scores = {}
        for spk in speakers:
            full_text = " ".join(speaker_texts[spk])
            stats = speaker_stats[spk]

            questions = self._count_questions(full_text)
            advisor_kw = self._count_keywords(full_text, ADVISOR_KEYWORDS)
            patient_kw = self._count_keywords(full_text, PATIENT_KEYWORDS)
            duration = stats["total_duration"]
            num_segments = stats["num_segments"]

            # Normalize by number of segments to avoid bias from talkative speakers
            questions_per_seg = questions / max(num_segments, 1)
            advisor_kw_per_seg = advisor_kw / max(num_segments, 1)
            patient_kw_per_seg = patient_kw / max(num_segments, 1)

            # Weighted advisor score (higher = more likely Health Advisor)
            advisor_score = (
                questions_per_seg * 3.0 +     # Questions are strong signal
                advisor_kw_per_seg * 2.0 +     # Advisory keywords
                (duration / 60.0) * 0.5        # Speaking time (mild signal)
            )

            # Weighted patient score (higher = more likely Local Resident)
            patient_score = (
                patient_kw_per_seg * 2.0 +     # Symptom/complaint keywords
                (1.0 / max(questions_per_seg, 0.1)) * 0.3  # Fewer questions
            )

            scores[spk] = {
                "advisor_score": advisor_score,
                "patient_score": patient_score,
                "details": {
                    "questions": questions,
                    "advisor_keywords": advisor_kw,
                    "patient_keywords": patient_kw,
                    "duration": duration,
                    "segments": num_segments,
                }
            }

        return scores

    def assign_roles(self, segments: list[dict], speaker_stats: dict) -> dict:
        """
        Assign Health Advisor / Local Resident roles using content analysis.

        Args:
            segments: Transcribed segments with speaker labels
            speaker_stats: Dict from diarizer.get_speaker_stats()

        Returns:
            role_map: {original_speaker_label: assigned_role}
        """
        speakers = list(speaker_stats.keys())

        if len(speakers) < 2:
            logger.warning("Less than 2 speakers detected. Assigning default role.")
            return {speakers[0]: HEALTH_ADVISOR} if speakers else {}

        scores = self._compute_speaker_scores(segments, speaker_stats)

        # The speaker with the higher (advisor_score - patient_score) is the Health Advisor
        speaker_net_scores = {
            spk: scores[spk]["advisor_score"] - scores[spk]["patient_score"]
            for spk in speakers
        }

        sorted_speakers = sorted(speaker_net_scores.items(), key=lambda x: x[1], reverse=True)

        role_map = {
            sorted_speakers[0][0]: HEALTH_ADVISOR,
            sorted_speakers[1][0]: LOCAL_RESIDENT,
        }

        logger.info("Roles assigned via keyword + question analysis:")
        for spk, role in role_map.items():
            d = scores[spk]["details"]
            net = speaker_net_scores[spk]
            logger.info(
                f"  {role} ← {spk} | "
                f"questions={d['questions']}, "
                f"advisor_kw={d['advisor_keywords']}, "
                f"patient_kw={d['patient_keywords']}, "
                f"duration={d['duration']:.1f}s, "
                f"net_score={net:.2f}"
            )

        return role_map

    def apply_roles(self, segments: list[dict], role_map: dict) -> list[dict]:
        """Replace raw speaker labels with assigned roles."""
        role_segments = []
        for seg in segments:
            new_seg = seg.copy()
            new_seg["role"] = role_map.get(seg["speaker"], "Unknown")
            role_segments.append(new_seg)
        return role_segments

    def format_transcript(self, segments: list[dict]) -> str:
        """Format segments into a timestamped dialogue transcript."""
        lines = []
        for seg in segments:
            role = seg.get("role", seg.get("speaker", "Unknown"))
            text = seg.get("text", "")
            timestamp = f"[{seg['start']:.1f}s - {seg['end']:.1f}s]"
            lines.append(f"{role} {timestamp}: {text}")
        return "\n\n".join(lines)

    def format_transcript_simple(self, segments: list[dict]) -> str:
        """Format without timestamps — cleaner for summarization input."""
        lines = []
        for seg in segments:
            role = seg.get("role", seg.get("speaker", "Unknown"))
            text = seg.get("text", "")
            lines.append(f"{role}: {text}")
        return "\n\n".join(lines)
