# Phase 2 Summary - Arabic ASR with Whisper

## Implementation Approach

Phase 2 builds a simple Arabic Automatic Speech Recognition system inspired by the VoxArabica paper. The implementation uses Whisper because VoxArabica discusses strong pretrained models for Arabic ASR, and Whisper is easier to use in a student project than building an ASR model from scratch.

The project includes preprocessing, training, evaluation, inference, and a small Gradio demo.

## Architecture

The system uses a pretrained Whisper encoder-decoder model:

1. Audio is loaded and resampled to 16 kHz.
2. The Whisper feature extractor converts the waveform into log-Mel input features.
3. The Whisper tokenizer converts Arabic transcript text into token IDs.
4. The model is fine-tuned to predict Arabic text from Arabic speech.
5. During inference, the model generates Arabic transcription text from a new audio file.

## Dataset

The recommended dataset is Mozilla Common Voice Arabic. The code also supports a local dataset folder with a `data.csv` file. This makes the project usable even if the dataset was downloaded manually.

The local CSV should contain:

- `audio` or `path`: audio file path
- `text` or `sentence`: transcript
- `split`: optional train, validation, or test label

## Preprocessing

The preprocessing script:

- Loads Arabic speech data.
- Resamples all audio to 16 kHz.
- Removes Arabic diacritics.
- Normalizes Arabic letters such as `أ`, `إ`, and `آ` to `ا`.
- Converts `ى` to `ي`.
- Removes punctuation and extra spaces.
- Prepares Whisper input features and transcript labels.

## Training

Training uses HuggingFace `Seq2SeqTrainer`. The default model is `openai/whisper-tiny` because it is lightweight and suitable for Colab. The training script uses small defaults such as 200 training samples and 100 steps so the project can run as a demonstration.

For better accuracy, the number of samples and steps can be increased, or `openai/whisper-small` can be used.

## Evaluation

The evaluation script calculates:

- WER: Word Error Rate
- CER: Character Error Rate

It also prints example predictions beside the real transcripts so the results are easier to explain in the demo.

## Challenges

- Arabic has different dialects and writing styles.
- Text normalization is important because Arabic letters can appear in multiple forms.
- Small models and small datasets produce limited accuracy.
- Training speech models can be slow without a GPU.

## Limitations

This project is intentionally simple and student-level. It does not include advanced hyperparameter tuning, production deployment, model compression, streaming transcription, or large-scale dataset cleaning.

