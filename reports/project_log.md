# Phase 2 Arabic ASR Project Log

This file records the work done for Phase 2 so the project context is easy to review later.

## Step 1 - Project setup

- Created the `phase2_arabic_asr/` folder.
- Added the requested subfolders: `src/`, `notebooks/`, `reports/`, and `checkpoints/`.
- Planned a simple student-level Whisper fine-tuning project using HuggingFace, Common Voice Arabic or a local dataset, jiwer/evaluate metrics, and Gradio.

## Step 2 - Core files

- Added `requirements.txt`.
- Added source scripts for preprocessing, training, evaluation, inference, and Gradio demo.
- Added the README, Phase 2 summary report, presentation outline, and Colab-ready notebook.

## Step 3 - Sanity checks and fixes

- Ran Python compile checks for all scripts.
- Validated the notebook JSON structure.
- Updated evaluation so local and Common Voice audio are decoded and resampled to 16 kHz before inference.
- Ran a no-bytecode syntax check after Windows blocked writing a generated `.pyc` file.
- Dependency-level script help checks were limited because the local environment does not currently have all ML packages installed, including `librosa`.
- Adjusted the training arguments to use the common `evaluation_strategy` name for better Colab compatibility.
- Added `checkpoints/.gitkeep` so the checkpoint folder is present before training.

## Step 4 - End-to-end verification

- Created a local virtual environment with `python -m venv .venv`.
- Installed dependencies with `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- Verified installed package versions included `transformers 5.7.0`, `datasets 4.8.5`, `torch 2.11.0+cpu`, and `gradio 6.14.0`.
- The requested Common Voice training command was tested:
  `python src/train.py --dataset_name common_voice --output_dir checkpoints/whisper-arabic-cv-smoke --max_train_samples 20 --max_eval_samples 5 --max_steps 5`
- Common Voice failed in this environment because HuggingFace returned no data files for `mozilla-foundation/common_voice_17_0` Arabic. The code now shows a clear fallback message.
- Added `src/create_sample_dataset.py` to create a tiny local CSV/audio dataset for smoke testing.
- Updated local dataset support to accept `audio_path,text,split` as well as `audio` or `path`.
- Replaced fragile `datasets` audio decoding with direct `librosa` loading to avoid TorchCodec/FFmpeg runtime errors on Windows.
- Updated `train.py` to support both `eval_strategy` and `evaluation_strategy`, and both `processing_class` and `tokenizer`, depending on the installed Transformers version.
- Removed the `datasets[audio]` requirement because the project now uses `librosa` for audio loading.

## Step 5 - Commands that worked

These commands worked locally:

```bash
python src/create_sample_dataset.py --output_dir sample_data/local_arabic
python src/train.py --dataset_name local --dataset_dir sample_data/local_arabic --output_dir checkpoints/whisper-arabic --max_train_samples 20 --max_eval_samples 5 --max_steps 5
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir sample_data/local_arabic --split test --max_samples 5
python src/infer.py sample_data/local_arabic/audio/sample_test.wav --model_dir checkpoints/whisper-arabic
python src/app.py
```

Results:

- Training completed in 5 steps and saved `checkpoints/whisper-arabic`.
- Evaluation completed on the local test split and printed `WER: 1.0000` and `CER: 0.7368`.
- Inference completed and printed an Arabic transcription.
- Gradio started successfully and returned HTTP 200 at `http://127.0.0.1:7860`.

Limitations:

- The smoke dataset uses generated tones, not real Arabic speech, so its WER/CER are not meaningful for model quality.
- Real results require Common Voice Arabic or another real Arabic speech dataset.
- Common Voice may require HuggingFace login or dataset access changes.

## Step 6 - Final submission polish

- Added `reports/final_phase2_report.md`.
- Added `reports/demo_video_script.md`.
- Added `reports/final_presentation_slides.md`.
- Added a Mermaid architecture diagram to `README.md`.
- Added a final submission checklist to `README.md`.
