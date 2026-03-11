"""
Stage 5: Text Summarization using Local Ollama

- Takes a diarized transcript as input
- Generates a high-quality, structured medical summary natively on-device
- Communicates directly with localhost:11434 using the Ollama REST API
"""

import logging
import requests
import json
import time
from deep_translator import GoogleTranslator

logger = logging.getLogger(__name__)


class OllamaSummarizer:
    """Summarization using a local Ollama daemon (offline on-device)."""

    def __init__(self, model_name: str = None):
        """Initialize connection parameters for local Ollama."""
        logger.info(f"Connecting to Local Ollama API at http://localhost:11434...")
        self.api_url = "http://localhost:11434/api/generate"
        self.tags_url = "http://localhost:11434/api/tags"
        if not self._check_connection():
            self.model_name = "qwen2.5:1.5b" # default fallback
        else:
            self.model_name = model_name if model_name else self._get_first_available_model()

    def _check_connection(self) -> bool:
        """Ping the Ollama server to ensure the daemon is running."""
        try:
            res = requests.get("http://localhost:11434/")
            if res.status_code == 200:
                logger.info("✓ Successfully connected to local Ollama daemon.")
                return True
            else:
                logger.warning(f"Ollama daemon responded with status code: {res.status_code}")
                return False
        except requests.exceptions.ConnectionError:
            logger.error("\n" + "!"*60)
            logger.error("CRITICAL: Cannot connect to Ollama. Is the app running?")
            logger.error("Please open 'Ollama' from your Applications folder.")
            logger.error("!"*60 + "\n")
            return False

    def _get_first_available_model(self) -> str:
        """Discover the first downloaded model in the user's Ollama library."""
        try:
            res = requests.get(self.tags_url)
            models = res.json().get("models", [])
            if models:
                first_model = models[0]["name"]
                logger.info(f"✓ Dynamically discovered local model: {first_model}")
                return first_model
            else:
                logger.warning("No models found via /api/tags! Defaulting to qwen2.5:1.5b")
                return "qwen2.5:1.5b"
        except Exception as e:
            logger.warning(f"Failed to fetch model tags ({e}), defaulting to qwen2.5:1.5b")
            return "qwen2.5:1.5b"

    def _build_prompt(self, transcript: str) -> str:
        """Construct the prompt instructing the local model on how to summarize."""
        
        return f"""You are an expert medical transcriptionist. Read the following health consultation transcript and write a concise clinical summary.

CRITICAL FORMAT RULES:
- Write ONE single flowing narrative paragraph.
- Do NOT use headings, bullet points, numbered lists, or bold text.
- Do NOT use markdown formatting of any kind.
- Write in third person ("The patient complains of...", "She reports...", "Her mother has...").
- Use professional medical language.

CONTENT TO INCLUDE (in this order, as a flowing paragraph):
1. Patient's chief complaints and symptoms (with duration, severity)
2. Any tests, diagnoses, or treatments already done
3. Current medications or remedies being taken
4. Diet, lifestyle, and daily habits mentioned
5. Family health issues (mother, father, siblings, in-laws)
6. Advisor's recommendations and next steps

EXAMPLE 1:
"The patient complains of bilateral hand pain for 2-3 months, initially managed with medication and now with 15 minutes of daily morning exercise. An X-ray was done, and doctors diagnosed it as a nerve problem. She has normal menstrual cycles, associated with abdominal pain that she manages with hot-water fomentation. Her elder sister has neurological issues and is on regular medication from a government hospital for the past 6 months."

EXAMPLE 2:
"The patient says that she has occasional episodes of low blood pressure, which she manages by taking ORS. She complains of headaches while sewing, relieved by eye drops. She also complains of recurrent ear numbness and pain that return when she discontinues medication. The patient complains of poor appetite, difficulty gaining weight, weakness and irritability. Her mother has a history of thyroid disease and typhoid in 2013 and currently takes blood pressure medication."

TRANSCRIPT TO SUMMARIZE:
------------------------
{transcript}
------------------------

Write the summary now as a single narrative paragraph:"""

    def _build_extraction_prompt(self, chunk: str) -> str:
        """Prompt to extract facts from a chunk of a long transcript."""
        return f"""You are an expert medical transcriptionist. Read the following portion of a health consultation transcript.
Extract ALL medical facts, symptoms, medical history, family history, and recommendations mentioned in this portion.
Be concise and factual. List them out.

TRANSCRIPT CHUNK:
------------------------
{chunk}
------------------------

Extracted Facts:"""

    def _call_ollama(self, prompt: str) -> str:
        """Helper to call Ollama generate API."""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2, # Low temperature for factual consistency
                "num_predict": 1024, # Output length
            }
        }
        res = requests.post(self.api_url, json=payload, timeout=300)
        res.raise_for_status()
        return res.json().get("response", "").strip()

    def summarize(self, transcript: str) -> dict:
        """
        Generate summary using Local Ollama API.
        
        Args:
            transcript: Diarized transcript with roles (string format)
            
        Returns:
            {"extractive": str, "abstractive": str, "full_response": str}
        """
        logger.info(f"Generating summary with local {self.model_name}...")
        
        # 1. Translate Transcript explicitly so it can be saved
        logger.info("Translating transcript to English via deep-translator...")
        try:
            translator = GoogleTranslator(source='hi', target='en')
            # Google Translate free API: 5000 char limit, rate-limited
            # Use smaller 2000-char chunks with delays to avoid failures
            lines = transcript.split('\n')
            translated_lines = []
            chunk = []
            chunk_len = 0
            chunk_count = 0
            
            for line in lines:
                if not line.strip():
                    translated_lines.append("")
                    continue
                # If adding this line would exceed limit, translate current chunk
                if chunk_len + len(line) + 1 > 2000 and chunk:
                    batch_text = '\n'.join(chunk)
                    # Retry up to 3 times per chunk
                    translated_text = None
                    for attempt in range(3):
                        try:
                            translated_text = translator.translate(batch_text)
                            break
                        except Exception as chunk_err:
                            logger.warning(f"  Chunk {chunk_count} attempt {attempt+1} failed: {chunk_err}")
                            time.sleep(1)  # Wait before retry
                    if translated_text:
                        translated_lines.extend(translated_text.split('\n'))
                    else:
                        # If all retries fail, keep original text for this chunk
                        logger.warning(f"  Chunk {chunk_count} translation failed, keeping original")
                        translated_lines.extend(chunk)
                    chunk = []
                    chunk_len = 0
                    chunk_count += 1
                    time.sleep(0.5)  # Rate-limit delay between chunks
                chunk.append(line)
                chunk_len += len(line) + 1
            
            # Translate remaining chunk
            if chunk:
                batch_text = '\n'.join(chunk)
                translated_text = None
                for attempt in range(3):
                    try:
                        translated_text = translator.translate(batch_text)
                        break
                    except Exception as chunk_err:
                        logger.warning(f"  Final chunk attempt {attempt+1} failed: {chunk_err}")
                        time.sleep(1)
                if translated_text:
                    translated_lines.extend(translated_text.split('\n'))
                else:
                    translated_lines.extend(chunk)
                chunk_count += 1
            
            english_transcript = '\n'.join(translated_lines)
            logger.info(f"✓ English translation completed ({chunk_count} chunks processed)")
        except Exception as e:
            logger.warning(f"Translation failed: {e}. Falling back to asking Ollama to read Hindi natively.")
            english_transcript = transcript

        # Check if Map-Reduce is needed for long transcripts
        try:
            start_time = time.time()
            if len(english_transcript) > 3000:
                logger.info("Transcript is long (>3000 chars). Using Map-Reduce approach.")
                # Split transcript roughly in half by lines
                lines = english_transcript.split('\n')
                mid = len(lines) // 2
                part1 = '\n'.join(lines[:mid])
                part2 = '\n'.join(lines[mid:])
                
                logger.info("Extracting facts from Part 1...")
                facts1 = self._call_ollama(self._build_extraction_prompt(part1))
                
                logger.info("Extracting facts from Part 2...")
                facts2 = self._call_ollama(self._build_extraction_prompt(part2))
                
                combined_facts = f"FACTS FROM PART 1:\n{facts1}\n\nFACTS FROM PART 2:\n{facts2}"
                logger.info("Combining facts into final summary...")
                prompt = self._build_prompt(combined_facts)
                summary_text = self._call_ollama(prompt)
            else:
                prompt = self._build_prompt(english_transcript)
                summary_text = self._call_ollama(prompt)
                
            duration = time.time() - start_time
            logger.info(f"✓ Summary generated successfully via completely local {self.model_name} in {duration:.1f}s")

            return {
                "extractive": "Local Ollama provides abstractive/structured summaries natively.",
                "abstractive": summary_text,
                "translated": english_transcript,
                "full_response": summary_text
            }

        except requests.exceptions.ConnectionError:
            error_msg = "Error: Cannot connect to localhost:11434. Ensure Ollama app is running."
            logger.error(error_msg)
            return {"extractive": error_msg, "abstractive": error_msg, "translated": error_msg, "full_response": error_msg}
        except Exception as e:
            logger.error(f"Ollama Generation error: {e}")
            import traceback
            traceback.print_exc()
            return {
                "extractive": f"Error: {e}",
                "abstractive": f"Error: {e}",
                "translated": f"Error: {e}",
                "full_response": f"Error: {e}"
            }

    def abstractive_only(self, transcript: str) -> str:
        """Quick abstractive summary only."""
        result = self.summarize(transcript)
        return result["abstractive"]
