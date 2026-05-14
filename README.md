# Arabic ASR Pipeline - Whisper Fine-Tuning

End-to-end Arabic automatic speech recognition project that turns a research paper study into a working ML pipeline: dataset preprocessing, Whisper fine-tuning, WER/CER evaluation, single-file inference, and a Gradio demo.

This is a portfolio-ready applied ML project. It shows the full loop a hiring reviewer cares about: selecting a model, preparing audio/text data, training under local/Colab constraints, evaluating with speech metrics, and wrapping the result in a usable demo.

## Hiring Signal

- Fine-tunes `openai/whisper-tiny` or `openai/whisper-small` on Arabic speech data.
- Supports both HuggingFace datasets and local CSV/audio datasets.
- Includes reproducible smoke-test data so the pipeline can be verified without large downloads.
- Reports WER and CER and keeps training/evaluation scripts separate from the demo UI.
- Provides a notebook, reports, presentation assets, and command-line scripts for reviewer inspection.

## Tech Stack

- Python
- HuggingFace Transformers and Datasets
- OpenAI Whisper checkpoints
- PyTorch
- Evaluate / jiwer metrics
- Gradio
- Jupyter Notebook

## Project Objective

This project implements Phase 2 of an Arabic Automatic Speech Recognition system based on the VoxArabica paper studied in Phase 1. The goal is to build a real, working ASR pipeline that can fine-tune a pretrained speech model, evaluate it using WER and CER, and run a simple demo interface.

## Selected Paper

The selected paper is **VoxArabica**, which studies Arabic speech recognition using modern pretrained ASR models such as Whisper and XLS-R. For this student implementation, Whisper is selected because it is easier to fine-tune, has strong multilingual support, and is well supported by HuggingFace.

## Model Choice

Default model:

```bash
openai/whisper-tiny
```

Use `openai/whisper-tiny` for fast experiments. If more GPU time is available, try:

```bash
openai/whisper-small
```

## System Architecture

```mermaid
flowchart LR
    A[Arabic audio dataset] --> B[Preprocessing]
    B --> C[Audio resampling to 16 kHz]
    B --> D[Arabic text cleaning]
    C --> E[Whisper processor]
    D --> E
    E --> F[Fine-tune Whisper]
    F --> G[Saved checkpoint]
    G --> H[Evaluation: WER and CER]
    G --> I[Inference script]
    G --> J[Gradio demo app]
```

## Folder Structure

```text
phase2_arabic_asr/
├── README.md
├── requirements.txt
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate_model.py
│   ├── infer.py
│   ├── create_sample_dataset.py
│   └── app.py
├── notebooks/
│   └── phase2_training_notebook.ipynb
├── reports/
│   ├── phase2_summary.md
│   ├── presentation_outline.md
│   └── project_log.md
└── checkpoints/
```

## Setup

Create an environment and install the required packages:

```bash
cd phase2_arabic_asr
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you want to run commands without activating the environment on Windows, use:

```bash
.venv\Scripts\python.exe src/train.py --help
```

On Google Colab, use:

```bash
pip install -r requirements.txt
```

## Dataset

The recommended dataset is Mozilla Common Voice Arabic. The scripts try to load it directly from HuggingFace:

```bash
python src/preprocess.py --dataset_name common_voice --output_dir processed_arabic_asr --max_train_samples 200 --max_eval_samples 50
```

Note: in the local verification environment, Common Voice Arabic did not load through HuggingFace and returned an empty/gated dataset error. If this happens, use the local dataset option below. On Colab, login first if needed:

```bash
huggingface-cli login
```

For a local dataset, create this format:

```text
my_arabic_dataset/
├── data.csv
└── audio/
    ├── sample1.wav
    └── sample2.wav
```

Example `data.csv`:

```csv
audio_path,text,split
audio/sample1.wav,مرحبا كيف حالك,train
audio/sample2.wav,هذا اختبار بسيط,validation
```

The code also accepts `audio` or `path` instead of `audio_path`. The `split` column is optional, but recommended.

Then run:

```bash
python src/preprocess.py --dataset_name local --dataset_dir path/to/my_arabic_dataset --output_dir processed_arabic_asr
```

For a quick smoke test without downloading a real dataset, generate a tiny local dataset:

```bash
python src/create_sample_dataset.py --output_dir sample_data/local_arabic
```

This sample dataset uses generated tones, not real speech. It is useful for checking that training, evaluation, inference, and the demo run, but it is not useful for real accuracy.

## Training

Train a small Whisper model:

```bash
python src/train.py --dataset_name common_voice --output_dir checkpoints/whisper-arabic --max_train_samples 200 --max_eval_samples 50 --max_steps 100
```

Train using a local dataset:

```bash
python src/train.py --dataset_name local --dataset_dir path/to/my_arabic_dataset --output_dir checkpoints/whisper-arabic --max_steps 100
```

Smoke training command tested locally:

```bash
python src/train.py --dataset_name local --dataset_dir sample_data/local_arabic --output_dir checkpoints/whisper-arabic --max_train_samples 20 --max_eval_samples 5 --max_steps 5
```

To use Whisper small:

```bash
python src/train.py --model_name openai/whisper-small --dataset_name common_voice --output_dir checkpoints/whisper-arabic-small --max_steps 100
```

## Evaluation

Evaluate the trained model with WER and CER:

```bash
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name common_voice --split test --max_samples 20
```

For local data:

```bash
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir path/to/my_arabic_dataset --split test --max_samples 20
```

Smoke evaluation command tested locally:

```bash
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir sample_data/local_arabic --split test --max_samples 5
```

Expected output:

```text
WER: 0.4500
CER: 0.1800

Example predictions:
Reference : مرحبا كيف حالك
Prediction: مرحبا كيف حالك
```

The exact numbers depend on dataset size, training time, and GPU availability.

## Inference

Transcribe one audio file:

```bash
python src/infer.py path/to/audio.wav --model_dir checkpoints/whisper-arabic
```

Smoke inference command tested locally:

```bash
python src/infer.py sample_data/local_arabic/audio/sample_test.wav --model_dir checkpoints/whisper-arabic
```

## Demo UI

Run the Gradio app:

```bash
python src/app.py
```

Open the local URL printed by Gradio, upload an Arabic audio file, and click **Transcribe**.

## Verified Local Smoke Test

These commands were tested on Windows using Python 3.11 and CPU-only PyTorch:

```bash
cd D:\Personal\Projects\phase2_arabic_asr
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/create_sample_dataset.py --output_dir sample_data/local_arabic
python src/train.py --dataset_name local --dataset_dir sample_data/local_arabic --output_dir checkpoints/whisper-arabic --max_train_samples 20 --max_eval_samples 5 --max_steps 5
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir sample_data/local_arabic --split test --max_samples 5
python src/infer.py sample_data/local_arabic/audio/sample_test.wav --model_dir checkpoints/whisper-arabic
python src/app.py
```

What worked:

- Requirements installed successfully in `.venv`.
- Local sample dataset generation worked.
- 5-step Whisper training completed and saved `checkpoints/whisper-arabic`.
- Evaluation printed WER, CER, and example prediction output.
- Inference printed an Arabic transcription.
- Gradio started successfully and returned HTTP 200 at `http://127.0.0.1:7860`.

Common Voice status:

- The requested Common Voice command was tested.
- It failed in this environment because HuggingFace returned no data files for `mozilla-foundation/common_voice_17_0` Arabic.
- The code now prints a clear fallback message and supports a local Arabic dataset folder.

## Limitations

- This is a student-level implementation, not a production system.
- Small training subsets give limited accuracy.
- Common Voice audio quality and dialect coverage vary.
- Common Voice may require HuggingFace login or may fail depending on the installed `datasets` version.
- Whisper tiny is fast but less accurate than larger models.
- The generated sample dataset is only for smoke testing because it is not real spoken Arabic.
- More training time and more Arabic data are needed for stronger results.

## Final Submission Checklist

- [x] Source code is included in `src/`.
- [x] Requirements are listed in `requirements.txt`.
- [x] README includes setup, training, evaluation, inference, and demo commands.
- [x] Local dataset fallback format is documented.
- [x] Final report is included at `reports/final_phase2_report.md`.
- [x] Demo video script is included at `reports/demo_video_script.md`.
- [x] Final slides outline is included at `reports/final_presentation_slides.md`.
- [x] Smoke training and evaluation commands were tested.
- [x] Gradio demo startup was tested.
- [ ] Replace the smoke dataset with real Arabic speech data before reporting final accuracy.
