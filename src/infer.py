"""Run Arabic speech recognition on one audio file."""

import argparse
import os

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from preprocess import clean_arabic_text


def transcribe_audio(audio_path: str, model_dir: str = "checkpoints/whisper-arabic") -> str:
    """Load an audio file and return its Arabic transcription."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file was not found: {audio_path}")
    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"Model folder was not found: {model_dir}. Train first or pass --model_dir."
        )

    processor = WhisperProcessor.from_pretrained(model_dir, language="Arabic", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
    input_features = processor.feature_extractor(
        audio_array,
        sampling_rate=sampling_rate,
        return_tensors="pt",
    ).input_features.to(device)

    with torch.no_grad():
        predicted_ids = model.generate(input_features)

    transcription = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return clean_arabic_text(transcription)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe one Arabic audio file.")
    parser.add_argument("audio_path", help="Path to a WAV/MP3/FLAC audio file.")
    parser.add_argument("--model_dir", default="checkpoints/whisper-arabic")
    args = parser.parse_args()

    transcription = transcribe_audio(args.audio_path, args.model_dir)
    print("Arabic transcription:")
    print(transcription)


if __name__ == "__main__":
    main()

