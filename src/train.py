"""
Fine-tune Whisper for Arabic ASR.

This script is intentionally lightweight so it can run on Google Colab with
openai/whisper-tiny and a small subset of the dataset.
"""

import argparse
import inspect
from dataclasses import dataclass
from typing import Dict, List, Union

import torch
from datasets import DatasetDict, load_from_disk
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from preprocess import preprocess_dataset


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad audio input features and transcript labels for Whisper training."""

    processor: WhisperProcessor

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def get_dataset(args: argparse.Namespace) -> DatasetDict:
    """Load a processed dataset, or preprocess the raw dataset if needed."""
    if args.processed_dataset_dir:
        print(f"Loading processed dataset from {args.processed_dataset_dir}...")
        return load_from_disk(args.processed_dataset_dir)

    return preprocess_dataset(
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        model_name=args.model_name,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper on Arabic speech.")
    parser.add_argument("--model_name", default="openai/whisper-tiny")
    parser.add_argument("--dataset_name", default="common_voice", choices=["common_voice", "local"])
    parser.add_argument("--dataset_dir", default=None, help="Folder with local data.csv and audio files.")
    parser.add_argument("--processed_dataset_dir", default=None)
    parser.add_argument("--output_dir", default="checkpoints/whisper-arabic")
    parser.add_argument("--max_train_samples", type=int, default=200)
    parser.add_argument("--max_eval_samples", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=25)
    parser.add_argument("--save_steps", type=int, default=25)
    args = parser.parse_args()

    dataset = get_dataset(args)
    if "train" not in dataset:
        raise ValueError("The dataset must contain a train split.")

    eval_split = "validation" if "validation" in dataset else "test"
    if eval_split not in dataset:
        raise ValueError("The dataset must contain validation or test data for evaluation during training.")

    processor = WhisperProcessor.from_pretrained(args.model_name, language="Arabic", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)

    model.generation_config.language = "arabic"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    training_arg_names = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    training_kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": 10,
        "max_steps": args.max_steps,
        "gradient_checkpointing": True,
        "fp16": torch.cuda.is_available(),
        "predict_with_generate": True,
        "generation_max_length": 225,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "logging_steps": 10,
        "report_to": [],
        "load_best_model_at_end": False,
        "push_to_hub": False,
        "do_train": True,
        "do_eval": True,
    }
    if "eval_strategy" in training_arg_names:
        training_kwargs["eval_strategy"] = "steps"
    else:
        training_kwargs["evaluation_strategy"] = "steps"

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "args": training_args,
        "model": model,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset[eval_split],
        "data_collator": data_collator,
    }
    trainer_arg_names = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in trainer_arg_names:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Training complete. Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
