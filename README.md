# Audio Summarization Pipeline for Health Consultations

This repository contains a pipeline for processing and summarizing audio recordings of health consultations between health advisors and residents. The system is designed to run locally on an 8GB M1 MacBook Air, ensuring data privacy and offline functionality.

## Overview

The pipeline automates the conversion of Hindi audio recordings into structured English medical summaries. It includes noise reduction, speaker diarization, speech-to-text transcription, role assignment, and abstractive summarization.

## Architecture and Memory Management

The pipeline is implemented in three sequential phases to manage memory constraints on 8GB machines. Each phase utilizes intermediate caching via pickle files, allowing the process to resume if interrupted.

1. **Phase 1: Preprocessing and Diarization**
   - Audio is normalized and noise is reduced.
   - Speaker diarization identifies individual speakers.
   - Models are unloaded from the GPU/RAM immediately after processing.

2. **Phase 2: Transcription and Role Assignment**
   - Whisper (medium model) is used for Hindi transcription.
   - Role assignment identifies the Health Advisor and the Resident based on speech patterns.
   - Transcripts are saved as intermediate results.

3. **Phase 3: Translation and Summarization**
   - Transcripts are translated from Hindi to English using chunked translation to handle length limits.
   - Summarization is performed using local LLMs (Gemma 3 1B or Qwen 2.5 1.5B) via Ollama.
   - A Map-Reduce strategy is used for long transcripts to ensure clinical accuracy.

## Evaluation

The quality of the generated summaries is evaluated against a ground truth dataset using:
- **ROUGE (1, 2, L):** Measures literal overlap with reference summaries.
- **BERTScore:** Uses semantic embeddings to measure the meaning similarity.

## Performance Results

Average scores achieved with Gemma 3 1B (Multi-shot + Map-Reduce):
- ROUGE-1 F1: 31.4%
- BERTScore F1: 84.6%

## Usage

### 1. Initial Setup
Run the setup script for your operating system:
- **Mac/Linux**: `./setup.sh`
- **Windows**: `setup.bat` (Double-click)

### 2. Configure API Keys
The pipeline is 100% local, but **Speaker Diarization** requires a Hugging Face token.
- Open `.env` and paste your token: `HF_TOKEN=your_token_here`

### 3. Run the Pipeline
Place your audio files in `data/raw_audio/` and simply run:
```bash
source venv/bin/activate
python pipeline.py
```

## Project Structure
- `pipeline.py`: Main execution script.
- `src/`: Core logic for diarization, transcription, and summarization.
- `data/`: All input and output data (Audio files are included for sharing).
- `setup.sh` / `setup.bat`: One-click environment installation.

## Technology Stack

- **Audio Processing:** librosa, noisereduce
- **Diarization:** pyannote.audio
- **Transcription:** openai-whisper
- **Translation:** deep-translator
- **Summarization:** Ollama (Gemma/Qwen)
- **Evaluation:** rouge-score, bert-score
