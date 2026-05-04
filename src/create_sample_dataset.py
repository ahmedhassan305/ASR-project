"""Create a tiny local dataset for checking that the ASR pipeline runs.

This is only a smoke-test dataset. The audio is simple generated tones, not
real spoken Arabic, so it is not useful for measuring model quality.
"""

import argparse
import csv
import math
import os
import wave


SAMPLE_RATE = 16000


def write_tone(path: str, frequency: float, seconds: float = 1.0) -> None:
    """Write a small mono WAV file using only the Python standard library."""
    total_samples = int(SAMPLE_RATE * seconds)
    amplitude = 9000

    with wave.open(path, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)

        frames = bytearray()
        for index in range(total_samples):
            value = int(amplitude * math.sin(2 * math.pi * frequency * index / SAMPLE_RATE))
            frames.extend(value.to_bytes(2, byteorder="little", signed=True))
        wav_file.writeframes(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny local Arabic ASR smoke dataset.")
    parser.add_argument("--output_dir", default="sample_data/local_arabic")
    args = parser.parse_args()

    audio_dir = os.path.join(args.output_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    rows = [
        ("audio/sample_train_1.wav", "مرحبا كيف حالك", "train", 330.0),
        ("audio/sample_train_2.wav", "هذا اختبار بسيط", "train", 440.0),
        ("audio/sample_train_3.wav", "نظام تعرف علي الكلام", "train", 550.0),
        ("audio/sample_val.wav", "اهلا وسهلا", "validation", 660.0),
        ("audio/sample_test.wav", "اللغة العربية جميلة", "test", 770.0),
    ]

    for relative_path, _text, _split, frequency in rows:
        write_tone(os.path.join(args.output_dir, relative_path), frequency)

    csv_path = os.path.join(args.output_dir, "data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["audio_path", "text", "split"])
        for relative_path, text, split, _frequency in rows:
            writer.writerow([relative_path, text, split])

    print(f"Created sample dataset at: {args.output_dir}")
    print(f"CSV file: {csv_path}")


if __name__ == "__main__":
    main()

