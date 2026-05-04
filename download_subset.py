from datasets import load_dataset, Audio
import os
import csv
import requests

DATASET_NAME = "MohamedRashad/common-voice-18-arabic"
OUTPUT_DIR = "real_data/common_voice_ar"
CLIPS_DIR = os.path.join(OUTPUT_DIR, "clips")
CSV_PATH = os.path.join(OUTPUT_DIR, "data.csv")

os.makedirs(CLIPS_DIR, exist_ok=True)

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

# Important: disables torchcodec decoding
dataset = dataset.cast_column("audio", Audio(decode=False))

rows = []
saved_count = 0

for i, sample in enumerate(dataset):
    if saved_count >= 200:
        break

    try:
        audio_info = sample["audio"]
        text = sample["sentence"]

        filename = f"sample_{saved_count}.mp3"
        filepath = os.path.join(CLIPS_DIR, filename)

        # Case 1: audio bytes already available
        if audio_info.get("bytes") is not None:
            with open(filepath, "wb") as f:
                f.write(audio_info["bytes"])

        # Case 2: audio path/URL available
        else:
            audio_path = audio_info.get("path")

            if audio_path is None:
                print(f"Skipped sample {i}: no audio path")
                continue

            response = requests.get(audio_path, timeout=20)

            if response.status_code != 200:
                print(f"Skipped sample {i}: download failed")
                continue

            with open(filepath, "wb") as f:
                f.write(response.content)

        split = "train" if saved_count < 180 else "test"

        rows.append({
            "audio_path": f"clips/{filename}",
            "text": text,
            "split": split
        })

        print(f"Saved {filename}")
        saved_count += 1

    except Exception as e:
        print(f"Skipped sample {i}: {e}")

with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["audio_path", "text", "split"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Dataset ready ✅ Saved {saved_count} samples")
print(f"CSV saved at: {CSV_PATH}")