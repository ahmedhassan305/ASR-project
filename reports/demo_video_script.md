# 5-Minute Demo Video Script

## 0:00 - 0:30 Project Intro

Hello, this is my Phase 2 final project for Arabic Automatic Speech Recognition. The goal of the project is to build a working system that takes Arabic speech audio and converts it into Arabic text. The project includes preprocessing, model fine-tuning, evaluation, inference, and a simple Gradio demo.

## 0:30 - 1:00 Selected Paper

The selected paper is VoxArabica. I used this paper because it focuses on Arabic speech recognition and discusses modern pretrained models such as Whisper and XLS-R. From Phase 1, I learned that Arabic ASR is challenging because of dialects, pronunciation differences, and text normalization.

## 1:00 - 1:45 Architecture

The system has a simple architecture. First, the dataset is loaded from either Common Voice Arabic or a local dataset folder. Then the audio is loaded and resampled to 16 kHz. The Arabic text is cleaned by removing diacritics, normalizing letters, and removing extra punctuation. After that, Whisper converts the audio into input features and the transcript into labels. The model is fine-tuned, evaluated, and then used for inference.

## 1:45 - 2:30 Training Command

For training, I used HuggingFace Transformers and the Whisper tiny model. Whisper tiny was selected because it is lightweight and easier to run for a student project.

The smoke training command is:

```bash
python src/train.py --dataset_name local --dataset_dir sample_data/local_arabic --output_dir checkpoints/whisper-arabic --max_train_samples 20 --max_eval_samples 5 --max_steps 5
```

For real results, I would increase the number of samples and training steps, and use real Arabic speech data.

## 2:30 - 3:10 Evaluation Command

The model is evaluated using WER and CER. WER means Word Error Rate, and CER means Character Error Rate. These metrics compare the model prediction with the correct transcript.

The evaluation command is:

```bash
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir sample_data/local_arabic --split test --max_samples 5
```

In the smoke test, the scores are not meant to show real accuracy because the sample dataset uses generated tones.

## 3:10 - 4:10 Gradio Demo

Now I run the demo application:

```bash
python src/app.py
```

This opens a local Gradio page. In the interface, I upload an Arabic audio file, keep the model folder as `checkpoints/whisper-arabic`, and click Transcribe. The system then returns the Arabic transcription in the output box.

## 4:10 - 4:45 Limitations

There are some limitations. The current project is a simple student-level implementation. Whisper tiny is fast but not the most accurate model. The smoke dataset is only used to test that the system runs, not to measure real ASR quality. Also, Common Voice Arabic may require HuggingFace login or may not load in some environments.

## 4:45 - 5:00 Closing

In conclusion, this project implements a complete Arabic ASR pipeline based on the VoxArabica paper. It includes training, evaluation, inference, and a working demo. Future work would include training on a larger real Arabic speech dataset and using a larger Whisper model for better accuracy.

