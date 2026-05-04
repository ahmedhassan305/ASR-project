"""
Dataset preprocessing for the Arabic Whisper ASR project.

The code supports two dataset sources:
1. Mozilla Common Voice Arabic from HuggingFace.
2. A local folder that contains a CSV file and audio files.

Expected local CSV columns:
- audio, audio_path, or path: path to the audio file
- sentence or text: Arabic transcript
- split: optional, values can be train, validation, or test
"""

import argparse
import os
import re
from typing import Dict

import librosa
from datasets import Audio, DatasetDict, load_dataset
from transformers import WhisperProcessor


ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
ARABIC_PUNCTUATION = "،؛؟ـ"
TARGET_SAMPLE_RATE = 16000


def clean_arabic_text(text: str) -> str:
    """Normalize Arabic text in a simple way suitable for a student ASR project."""
    if text is None:
        return ""

    text = str(text).strip()
    text = re.sub(ARABIC_DIACRITICS, "", text)

    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = text.translate(str.maketrans("", "", ARABIC_PUNCTUATION))
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _rename_columns(example: Dict) -> Dict:
    """Create standard column names used by the rest of the code."""
    if "sentence" in example:
        example["transcript"] = example["sentence"]
    elif "text" in example:
        example["transcript"] = example["text"]
    else:
        example["transcript"] = ""
    return example


def _fix_local_audio_path(example: Dict, dataset_dir: str) -> Dict:
    """Make relative local audio paths absolute so datasets can decode them."""
    audio_path = example.get("audio") or example.get("audio_path") or example.get("path")
    if isinstance(audio_path, str) and not os.path.isabs(audio_path):
        example["audio"] = os.path.join(dataset_dir, audio_path)
    elif audio_path:
        example["audio"] = audio_path
    return example


def load_audio_array(audio_value) -> tuple:
    """Load audio with librosa to avoid TorchCodec/FFmpeg issues on Windows."""
    if isinstance(audio_value, dict):
        if audio_value.get("array") is not None:
            return audio_value["array"], audio_value.get("sampling_rate", TARGET_SAMPLE_RATE)
        audio_path = audio_value.get("path")
    else:
        audio_path = audio_value

    if not audio_path:
        raise ValueError("Audio path is missing from the dataset row.")

    audio_array, sampling_rate = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)
    return audio_array, sampling_rate


def load_arabic_dataset(
    dataset_name: str = "common_voice",
    dataset_dir: str | None = None,
    common_voice_version: str = "mozilla-foundation/common_voice_17_0",
) -> DatasetDict:
    """Load Arabic data from Common Voice or a local CSV-based folder."""
    if dataset_name == "common_voice":
        print("Loading Mozilla Common Voice Arabic from HuggingFace...")
        try:
            dataset = load_dataset(common_voice_version, "ar")
        except Exception as error:
            raise RuntimeError(
                "Could not load Common Voice Arabic from HuggingFace. "
                "This dataset may require login, a token, or a compatible datasets version. "
                "Use --dataset_name local --dataset_dir path/to/dataset as the fallback."
            ) from error
        keep_splits = {}
        for split_name in ["train", "validation", "test"]:
            if split_name in dataset:
                keep_splits[split_name] = dataset[split_name]
        return DatasetDict(keep_splits)

    if dataset_name == "local":
        if not dataset_dir:
            raise ValueError("For local datasets, pass --dataset_dir.")

        csv_path = os.path.join(dataset_dir, "data.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Could not find {csv_path}. Place data.csv in the dataset folder."
            )

        print(f"Loading local dataset from {csv_path}...")
        raw_dataset = load_dataset("csv", data_files=csv_path)["train"]
        raw_dataset = raw_dataset.map(lambda row: _fix_local_audio_path(row, dataset_dir))

        if "split" in raw_dataset.column_names:
            dataset = DatasetDict()
            for split_name in ["train", "validation", "test"]:
                split_data = raw_dataset.filter(lambda row: row["split"] == split_name)
                if len(split_data) > 0:
                    dataset[split_name] = split_data
            if "train" not in dataset:
                raise ValueError("Local data.csv must contain at least one train row.")
            if "validation" not in dataset:
                dataset["validation"] = dataset["train"].select(range(min(2, len(dataset["train"]))))
            if "test" not in dataset:
                dataset["test"] = dataset["validation"]
            return dataset

        if len(raw_dataset) < 3:
            return DatasetDict(
                {
                    "train": raw_dataset,
                    "validation": raw_dataset,
                    "test": raw_dataset,
                }
            )

        split_dataset = raw_dataset.train_test_split(test_size=0.2, seed=42)
        validation_test = split_dataset["test"].train_test_split(test_size=0.5, seed=42)
        return DatasetDict(
            {
                "train": split_dataset["train"],
                "validation": validation_test["train"],
                "test": validation_test["test"],
            }
        )

    raise ValueError("dataset_name must be either 'common_voice' or 'local'.")


def prepare_dataset(batch: Dict, processor: WhisperProcessor) -> Dict:
    """Convert one row into Whisper input features and label token ids."""
    audio_array, sampling_rate = load_audio_array(batch["audio"])
    transcript = clean_arabic_text(batch["transcript"])

    batch["input_features"] = processor.feature_extractor(
        audio_array,
        sampling_rate=sampling_rate,
    ).input_features[0]
    batch["labels"] = processor.tokenizer(transcript).input_ids
    batch["clean_transcript"] = transcript
    return batch


def preprocess_dataset(
    dataset_name: str,
    dataset_dir: str | None,
    model_name: str,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> DatasetDict:
    """Load, clean, resample, and tokenize the dataset."""
    dataset = load_arabic_dataset(dataset_name=dataset_name, dataset_dir=dataset_dir)
    dataset = dataset.map(_rename_columns)
    if dataset_name == "common_voice":
        dataset = dataset.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE, decode=False))

    if max_train_samples and "train" in dataset:
        dataset["train"] = dataset["train"].select(range(min(max_train_samples, len(dataset["train"]))))
    if max_eval_samples:
        for split_name in ["validation", "test"]:
            if split_name in dataset:
                dataset[split_name] = dataset[split_name].select(
                    range(min(max_eval_samples, len(dataset[split_name])))
                )

    processor = WhisperProcessor.from_pretrained(model_name, language="Arabic", task="transcribe")

    columns_to_remove = {}
    for split_name, split_data in dataset.items():
        columns_to_remove[split_name] = [
            column for column in split_data.column_names if column not in ["audio", "transcript"]
        ]

    processed_dataset = DatasetDict()
    for split_name, split_data in dataset.items():
        processed_dataset[split_name] = split_data.map(
            lambda batch: prepare_dataset(batch, processor),
            remove_columns=columns_to_remove[split_name],
            desc=f"Preparing {split_name}",
        )
    return processed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Arabic speech data for Whisper.")
    parser.add_argument("--dataset_name", default="common_voice", choices=["common_voice", "local"])
    parser.add_argument("--dataset_dir", default=None, help="Folder with data.csv for local datasets.")
    parser.add_argument("--model_name", default="openai/whisper-tiny")
    parser.add_argument("--output_dir", default="processed_arabic_asr")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    args = parser.parse_args()

    processed_dataset = preprocess_dataset(
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        model_name=args.model_name,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
    processed_dataset.save_to_disk(args.output_dir)
    print(f"Saved processed dataset to: {args.output_dir}")


if __name__ == "__main__":
    main()
