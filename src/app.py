"""Simple Gradio demo for Arabic Whisper ASR."""

import os

import gradio as gr

from infer import transcribe_audio


DEFAULT_MODEL_DIR = os.environ.get("ASR_MODEL_DIR", "checkpoints/whisper-arabic")


def transcribe_for_demo(audio_path: str, model_dir: str) -> str:
    """Wrapper used by Gradio with friendly error messages."""
    if audio_path is None:
        return "Please upload or record an audio file first."

    selected_model_dir = model_dir.strip() or DEFAULT_MODEL_DIR
    try:
        return transcribe_audio(audio_path, selected_model_dir)
    except Exception as error:
        return f"Error: {error}"


with gr.Blocks(title="Arabic ASR Demo") as demo:
    gr.Markdown("# Arabic Speech Recognition Demo")
    gr.Markdown("Upload Arabic speech audio and the fine-tuned Whisper model will return a transcription.")

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(type="filepath", label="Arabic audio")
            model_dir_input = gr.Textbox(
                value=DEFAULT_MODEL_DIR,
                label="Model folder",
                placeholder="checkpoints/whisper-arabic",
            )
            transcribe_button = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            output_text = gr.Textbox(label="Transcription", lines=8, rtl=True)

    transcribe_button.click(
        fn=transcribe_for_demo,
        inputs=[audio_input, model_dir_input],
        outputs=output_text,
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
