# Final Phase 2 Report - Arabic ASR with Whisper

## Project Objective

The objective of this project is to build a working Arabic Automatic Speech Recognition system for Phase 2 of the final project. The system should take Arabic speech audio as input and produce Arabic text as output. It also includes preprocessing, training, evaluation, inference, and a simple demo interface.

## Selected Paper: VoxArabica

The selected paper is **VoxArabica**. This paper was used in Phase 1 because it focuses on Arabic speech recognition and discusses modern pretrained ASR models. It also shows the importance of using strong pretrained models for Arabic because Arabic has many dialects and different speaking styles.

## Why Whisper Was Used

Whisper was used because it is a multilingual speech recognition model and already supports Arabic. It is easier for a student project than building an ASR model from scratch. It is also available through HuggingFace Transformers, which makes fine-tuning and inference simpler.

The default model is `openai/whisper-tiny` because it is small and can run faster on limited resources. If more GPU time is available, `openai/whisper-small` can be used for better accuracy.

## System Architecture

The system has these main parts:

1. Dataset loading
2. Audio preprocessing
3. Arabic text cleaning
4. Whisper fine-tuning
5. Evaluation using WER and CER
6. Inference on one audio file
7. Gradio demo interface

The user can train the model using Common Voice Arabic or a local Arabic dataset folder.

## Dataset Approach

The original plan was to use Mozilla Common Voice Arabic from HuggingFace. This matches the project goal because it is an Arabic speech dataset with audio and transcripts.

During local testing, Common Voice Arabic did not load correctly from HuggingFace in the current environment. Because of that, the project also supports a local dataset folder. This makes the project easier to submit and test even if the online dataset is unavailable.

## Local Dataset Fallback Format

The local dataset should look like this:

```text
my_arabic_dataset/
├── data.csv
└── audio/
    ├── sample1.wav
    └── sample2.wav
```

The CSV file should use this format:

```csv
audio_path,text,split
audio/sample1.wav,مرحبا كيف حالك,train
audio/sample2.wav,هذا اختبار بسيط,validation
audio/sample3.wav,اللغة العربية جميلة,test
```

The code also accepts `audio` or `path` instead of `audio_path`. The `split` column is recommended because it clearly separates training, validation, and testing data.

## Preprocessing Steps

The preprocessing script performs these steps:

- Loads the audio and transcript data.
- Resamples audio to 16 kHz using `librosa`.
- Removes Arabic diacritics.
- Normalizes Arabic letters, such as converting `أ`, `إ`, and `آ` to `ا`.
- Converts `ى` to `ي`.
- Removes punctuation and extra spaces.
- Converts audio to Whisper input features.
- Converts Arabic transcripts to Whisper label token IDs.

These steps make the data cleaner and more consistent before training.

## Training Setup

Training is done using HuggingFace `Seq2SeqTrainer`. The model is loaded from HuggingFace and then fine-tuned on Arabic audio and text.

The lightweight smoke training command used during testing was:

```bash
python src/train.py --dataset_name local --dataset_dir sample_data/local_arabic --output_dir checkpoints/whisper-arabic --max_train_samples 20 --max_eval_samples 5 --max_steps 5
```

For a real dataset, the number of samples and training steps should be increased.

## Evaluation Using WER and CER

The evaluation script calculates:

- **WER**: Word Error Rate
- **CER**: Character Error Rate

WER measures word-level mistakes. CER measures character-level mistakes. CER is useful for Arabic because small spelling or normalization differences can affect the final transcript.

The smoke evaluation command was:

```bash
python src/evaluate_model.py --model_dir checkpoints/whisper-arabic --dataset_name local --dataset_dir sample_data/local_arabic --split test --max_samples 5
```

## Demo Application

The demo application uses Gradio. It allows the user to upload an audio file and receive an Arabic transcription.

The command is:

```bash
python src/app.py
```

Then the user opens the local Gradio link, usually:

```text
http://127.0.0.1:7860
```

## Results From Smoke Testing

The smoke test was done using a generated local sample dataset. This dataset uses simple generated tones and Arabic text labels. It is only for checking that the code runs.

Smoke test results:

- Training completed successfully for 5 steps.
- The model checkpoint was saved in `checkpoints/whisper-arabic`.
- Evaluation ran successfully.
- Inference ran successfully on one sample audio file.
- Gradio started successfully and returned HTTP 200.

The smoke evaluation printed:

```text
WER: 1.0000
CER: 0.7368
```

These numbers are not meaningful for real accuracy because the smoke dataset does not contain real Arabic speech.

## Limitations

- The project is student-level and not production-ready.
- The smoke dataset is not real speech, so it cannot show true ASR performance.
- Common Voice Arabic may require HuggingFace login or may fail depending on dataset access.
- Whisper tiny is fast but not as accurate as larger Whisper models.
- Training on CPU is slow.
- A larger Arabic dataset is needed for better results.

## Future Improvements

Future improvements could include:

- Training on the full Common Voice Arabic dataset.
- Using `openai/whisper-small` or a larger model.
- Adding more Arabic dialect data.
- Training for more steps.
- Improving Arabic text normalization.
- Saving evaluation results to a CSV file.
- Adding more examples to the Gradio demo.

## Conclusion

This Phase 2 project successfully builds a complete Arabic ASR pipeline using Whisper. It includes preprocessing, training, evaluation, inference, and a demo application. The project also includes a local dataset fallback so it can still run when the online dataset is unavailable. The current version is simple, clear, and suitable for a student final project submission.

