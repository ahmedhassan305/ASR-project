\# Arabic ASR Phase 2 - Running Instructions



\## Project Overview



This project implements a student-level Arabic Automatic Speech Recognition system inspired by the VoxArabica paper.



The system uses:



\- Python

\- PyTorch

\- HuggingFace Transformers

\- Whisper

\- Librosa

\- JiWER

\- Gradio



Main features:



\- Arabic speech dataset loading

\- Audio preprocessing

\- Whisper fine-tuning

\- WER and CER evaluation

\- Single-file inference

\- Gradio demo interface



\---



\## 1. Requirements



Recommended:



\- Python 3.10 or 3.11

\- Windows / Linux / macOS

\- At least 8 GB RAM

\- Internet connection for first-time package/model download



The project can run on CPU, but training is slow. GPU is better if available.



\---



\## 2. Clone the Repository





git clone https://github.com/ahmedhassan305/ASR-project.git

cd ASR-project

\## 3. Create Virtual Environment
Windows PowerShell
python -m venv .venv
.venv\Scripts\activate


\## 4. Install Dependencies
pip install --upgrade pip
pip install -r requirements.txt

If PyTorch is missing, install it manually:

pip install torch torchvision torchaudio



\## 5.Project Structure:

phase2_arabic_asr/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate_model.py
│   ├── infer.py
│   ├── app.py
│   └── create_sample_dataset.py
│
├── real_data/
│   └── common_voice_ar/
│       ├── clips/
│       └── data.csv
│
├── sample_data/
│   └── local_arabic/
│       ├── audio/
│       └── data.csv
│
├── checkpoints/
│   └── whisper-arabic-real/
│
├── reports/
├── notebooks/
├── README.md
├── requirements.txt
└── RUNNING_INSTRUCTIONS.md


\##6. Dataset Format

\##The local dataset must contain:


dataset_folder/
├── clips/
│   ├── sample_0.mp3
│   ├── sample_1.mp3
│   └── ...
└── data.csv

The data.csv file must have exactly these columns:
audio_path,text,split
clips/sample_0.mp3,الشاي مشروب شعبي في جميع انحاء العالم,train
clips/sample_1.mp3,عليه ان يمشي في الماء,test


Required columns:
| Column     | Meaning                                           |
| ---------- | ------------------------------------------------- |
| audio_path | Path to the audio file relative to dataset folder |
| text       | Correct Arabic transcript                         |
| split      | train / validation / test                         |

7. Dataset Used

For the final run, we used a subset of the Arabic Common Voice dataset from HuggingFace:

MohamedRashad/common-voice-18-arabic

Because of limited computing and network resources, only 200 samples were used:

180 training samples
20 test samples

This is enough for a student-level demonstration, but higher accuracy requires more data and longer training.

8. Train the Model

Run:

python src/train.py --dataset_name local --dataset_dir real_data/common_voice_ar --output_dir checkpoints/whisper-arabic-real --max_train_samples 200 --max_eval_samples 20 --max_steps 50

Expected result:

Training complete. Model saved to: checkpoints/whisper-arabic-real

Note:

Training on CPU may take several minutes.

9. Evaluate the Model

Run:

python src/evaluate_model.py --model_dir checkpoints/whisper-arabic-real --dataset_name local --dataset_dir real_data/common_voice_ar --split test --max_samples 20

Expected output includes:

WER: ...
CER: ...
Example predictions:
Reference:
Prediction:

In our run:

WER: 0.7182
CER: 0.2297

Interpretation:

WER is high because the model was trained using only 200 samples and 50 training steps.
CER is lower, which means the model often predicts similar Arabic character patterns even when full words are incorrect.
Results can improve with more data, longer training, and GPU training.
10. Run Single Audio Inference

Run:

python src/infer.py real_data/common_voice_ar/clips/sample_190.mp3 --model_dir checkpoints/whisper-arabic-real

You can replace sample_190.mp3 with any audio file path.

11. Run the Gradio Demo

Run:

python src/app.py

Open the local URL shown in the terminal, usually:

http://127.0.0.1:7860

Then:

Upload an Arabic audio file.
Wait for transcription.
View the predicted Arabic text.
12. Common Errors and Fixes
Error: ModuleNotFoundError: No module named 'torch'

Fix:

pip install torch torchvision torchaudio
Error: ModuleNotFoundError: No module named 'datasets'

Fix:

pip install datasets
Error: UTF-8 CSV decoding error

Make sure data.csv is saved as UTF-8.

In VS Code:

Bottom-right encoding button → Save with Encoding → UTF-8
Error: TorchCodec / FFmpeg error

Do not use HuggingFace automatic audio decoding on Windows.

This project uses local audio loading with Librosa to avoid TorchCodec and FFmpeg dependency issues.

13. Demo Explanation

During the demo, say:

This project implements an Arabic speech recognition system inspired by VoxArabica.
We used a subset of the Common Voice Arabic dataset.
The system preprocesses Arabic speech, fine-tunes a Whisper model, evaluates using WER and CER, and provides a Gradio demo interface.

Then show:

The dataset folder.
The training command.
The evaluation output.
The Gradio app.
The transcription result.
14. Limitations

Current limitations:

Small dataset subset
Limited training steps
CPU training
No dialect classification module
No external Arabic language model
15. Future Improvements

Possible improvements:

Use 10+ hours of Arabic speech data
Train for more steps
Use GPU
Add dialect identification
Add beam search decoding
Add Arabic language model post-processing
Evaluate per dialect
16. Final Notes

This project is a simplified student-level implementation inspired by VoxArabica.

It does not reproduce the original VoxArabica codebase exactly. Instead, it follows the main idea using Whisper-based Arabic ASR, dataset preprocessing, fine-tuning, evaluation, and a working demo interface.


Save it.

