"""Gradio Web UI for the Bollywood Song Generator.

Single-click generation: enter mood → get a complete song.
"""

import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

from src.config import load_config
from src.exceptions import PipelineError, ValidationError
from src.pipeline import Pipeline
from src.utils import setup_logging
from src.validators import validate_mood

setup_logging()
logger = logging.getLogger("bollywood_pipeline")
config = load_config(Path("pipeline_config.yaml"))

SINGER_NAMES = [profile.name for profile in config.singers.values()]
if not SINGER_NAMES:
    SINGER_NAMES = ["Arijit Singh"]


def generate_song(
    mood: str, singer_name: str, output_format: str
) -> Tuple[Optional[str], str]:
    """Run the full pipeline and return the final audio path + status."""
    try:
        validate_mood(mood)
    except ValidationError as e:
        return None, f"❌ {e}"

    try:
        start = time.time()
        pipeline = Pipeline(config_path="pipeline_config.yaml")
        output_path = pipeline.run(
            mood=mood,
            singer_name=singer_name if singer_name else None,
            output_format=output_format,
        )
        elapsed = time.time() - start
        return str(output_path), f"✅ Song generated in {elapsed:.1f}s"
    except PipelineError as e:
        return None, f"❌ {e}"
    except Exception as e:
        return None, f"❌ Unexpected error: {e}"


with gr.Blocks(title="🎵 Bollywood Song Generator", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🎵 Bollywood Song Generator")
    gr.Markdown(
        "Enter a mood, pick a singer, and generate a complete Bollywood song "
        "— lyrics, melody, singing, beat, and mastering."
    )

    with gr.Row():
        mood_input = gr.Textbox(
            label="Mood / Feeling",
            placeholder="e.g., romantic monsoon, heartbreak, celebration...",
            scale=4,
        )
    with gr.Row():
        singer_dropdown = gr.Dropdown(
            choices=SINGER_NAMES,
            value=SINGER_NAMES[0] if SINGER_NAMES else None,
            label="Singer Voice",
            scale=2,
        )
        format_dropdown = gr.Dropdown(
            choices=["wav", "mp3"], value="wav", label="Output Format", scale=1
        )
        generate_btn = gr.Button("🎶 Generate Song", variant="primary", scale=1)

    status = gr.Markdown("")
    final_audio = gr.Audio(label="🎵 Generated Song", type="filepath")

    generate_btn.click(
        fn=generate_song,
        inputs=[mood_input, singer_dropdown, format_dropdown],
        outputs=[final_audio, status],
    )

if __name__ == "__main__":
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)
