# Final Presentation Slides Outline

## Slide 1 - Title

- Arabic Automatic Speech Recognition
- Phase 2 Final Project
- Based on VoxArabica
- Student name and course information

## Slide 2 - Phase 1 Recap

- Phase 1 focused on researching Arabic ASR.
- Main paper: VoxArabica.
- Arabic ASR is difficult because of dialects, pronunciation, and text variation.
- Pretrained models help reduce the need to train from scratch.

## Slide 3 - Selected Paper

- Paper: VoxArabica.
- Focus: Arabic speech recognition.
- Discusses modern ASR models such as Whisper and XLS-R.
- Motivated the use of pretrained models for this implementation.

## Slide 4 - Implementation Architecture

- Dataset loading.
- Audio preprocessing.
- Arabic text cleaning.
- Whisper fine-tuning.
- Evaluation with WER and CER.
- Inference and Gradio demo.

## Slide 5 - Dataset and Preprocessing

- Main dataset option: Common Voice Arabic.
- Fallback option: local dataset folder.
- Local CSV format: `audio_path,text,split`.
- Audio is resampled to 16 kHz.
- Arabic text is normalized and cleaned.

## Slide 6 - Training

- Model: `openai/whisper-tiny`.
- Framework: HuggingFace Transformers.
- Training method: `Seq2SeqTrainer`.
- Lightweight settings are used for Colab and local testing.
- Larger training runs can improve accuracy.

## Slide 7 - Evaluation

- Metrics: WER and CER.
- WER checks word-level errors.
- CER checks character-level errors.
- Evaluation prints example predictions and reference transcripts.
- Smoke test confirmed that the evaluation script works.

## Slide 8 - Demo

- Demo tool: Gradio.
- User uploads an Arabic audio file.
- Model returns Arabic transcription.
- Command: `python src/app.py`.
- Local URL: usually `http://127.0.0.1:7860`.

## Slide 9 - Challenges

- Common Voice Arabic may require HuggingFace login or may not load in some environments.
- Windows audio decoding caused TorchCodec/FFmpeg issues, so `librosa` was used instead.
- CPU training is slow.
- Small datasets and short training give weak accuracy.

## Slide 10 - Conclusion

- A complete Arabic ASR pipeline was implemented.
- The project includes preprocessing, training, evaluation, inference, and demo UI.
- Whisper was a practical choice for a student project.
- Future work: larger Arabic dataset, longer training, and larger Whisper model.

