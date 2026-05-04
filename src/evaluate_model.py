"""Evaluate a fine-tuned Arabic Whisper model using WER and CER."""

import argparse
from typing import List

import torch
from datasets import Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from preprocess import TARGET_SAMPLE_RATE, clean_arabic_text, load_arabic_dataset, load_audio_array


def levenshtein_distance(a: List[str], b: List[str]) -> int:
    """Small fallback edit-distance function used if jiwer/evaluate is unavailable."""
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        current = [i]
        for j, token_b in enumerate(b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (token_a != token_b)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def simple_wer(predictions: List[str], references: List[str]) -> float:
    edits = 0
    total_words = 0
    for prediction, reference in zip(predictions, references):
        pred_words = prediction.split()
        ref_words = reference.split()
        edits += levenshtein_distance(pred_words, ref_words)
        total_words += max(1, len(ref_words))
    return edits / total_words


def simple_cer(predictions: List[str], references: List[str]) -> float:
    edits = 0
    total_chars = 0
    for prediction, reference in zip(predictions, references):
        edits += levenshtein_distance(list(prediction), list(reference))
        total_chars += max(1, len(reference))
    return edits / total_chars


def calculate_metrics(predictions: List[str], references: List[str]) -> tuple[float, float]:
    """Calculate WER and CER with jiwer when available, otherwise use local fallback."""
    try:
        import jiwer

        return jiwer.wer(references, predictions), jiwer.cer(references, predictions)
    except Exception:
        return simple_wer(predictions, references), simple_cer(predictions, references)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Arabic Whisper ASR.")
    parser.add_argument("--model_dir", default="checkpoints/whisper-arabic")
    parser.add_argument("--dataset_name", default="common_voice", choices=["common_voice", "local"])
    parser.add_argument("--dataset_dir", default=None)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--max_samples", type=int, default=20)
    args = parser.parse_args()

    dataset = load_arabic_dataset(dataset_name=args.dataset_name, dataset_dir=args.dataset_dir)
    if args.split not in dataset:
        available = ", ".join(dataset.keys())
        raise ValueError(f"Split '{args.split}' was not found. Available splits: {available}")

    if args.dataset_name == "common_voice":
        dataset = dataset.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE, decode=False))
    data = dataset[args.split].select(range(min(args.max_samples, len(dataset[args.split]))))

    processor = WhisperProcessor.from_pretrained(args.model_dir, language="Arabic", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    predictions = []
    references = []

    print(f"Evaluating {len(data)} samples on {device}...")
    for example in data:
        audio_array, sampling_rate = load_audio_array(example["audio"])
        reference_text = clean_arabic_text(example.get("sentence") or example.get("text") or "")

        input_features = processor.feature_extractor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            predicted_ids = model.generate(input_features)

        prediction = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        prediction = clean_arabic_text(prediction)

        predictions.append(prediction)
        references.append(reference_text)

    wer_score, cer_score = calculate_metrics(predictions, references)
    print(f"WER: {wer_score:.4f}")
    print(f"CER: {cer_score:.4f}")

    print("\nExample predictions:")
    for index, (prediction, reference) in enumerate(zip(predictions[:5], references[:5]), start=1):
        print(f"\nExample {index}")
        print(f"Reference : {reference}")
        print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
