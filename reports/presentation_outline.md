# 10-Minute Presentation Outline

## 1. Introduction - 1 minute

- Project title: Arabic Automatic Speech Recognition using Whisper.
- Phase 2 goal: build a working Arabic ASR system based on Phase 1 research.
- Main output: preprocessing, training, evaluation, inference, and demo UI.

## 2. Paper Selection Rationale - 1 minute

- Selected paper: VoxArabica.
- The paper focuses on Arabic ASR and modern pretrained models.
- It shows that pretrained models such as Whisper and XLS-R are useful for Arabic speech.

## 3. Phase 1 Findings - 1 minute

- Arabic ASR is challenging because of dialects, pronunciation differences, and text normalization.
- Pretrained multilingual models reduce the need to train from scratch.
- Evaluation should use WER and CER to measure transcription errors.

## 4. Implementation Approach - 2 minutes

- Used Whisper through HuggingFace Transformers.
- Default model is `openai/whisper-tiny`.
- The system supports Common Voice Arabic and local datasets.
- The pipeline includes preprocessing, fine-tuning, evaluation, and inference.

## 5. Dataset and Preprocessing - 1 minute

- Dataset: Mozilla Common Voice Arabic or a local Arabic audio dataset.
- Audio is resampled to 16 kHz.
- Arabic text is cleaned by removing diacritics, normalizing letters, and removing punctuation.
- Clean audio and text are prepared for Whisper.

## 6. Training and Evaluation - 1.5 minutes

- Training uses HuggingFace `Seq2SeqTrainer`.
- Small training settings are used so the project can run on Colab.
- Evaluation reports WER and CER.
- Example predictions are printed to compare model output with real transcripts.

## 7. Demo Flow - 1 minute

- Run `python src/app.py`.
- Upload an Arabic audio file.
- Click Transcribe.
- Show the generated Arabic transcription.

## 8. Results, Challenges, and Limitations - 1.5 minutes

- Results depend on training time, dataset size, and model size.
- Whisper tiny is fast but not the most accurate.
- Arabic dialects and noisy audio are difficult.
- Future improvements: larger dataset, Whisper small/base, better cleaning, and longer training.

