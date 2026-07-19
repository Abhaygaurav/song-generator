"""Gradio Web UI for the Bollywood Song Generator.

Step-by-step interactive flow:
1. Enter mood → generate lyrics
2. Review lyrics → pick a singer → synthesize vocals (DiffSinger)
3. Generate beat → align → mix → play final song
"""

import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

from src.config import load_config
from src.exceptions import PipelineError, ValidationError
from src.lyrics_generator import LyricsGenerator, StructuredLyrics
from src.utils import create_output_dir, setup_logging
from src.validators import validate_mood

setup_logging()
logger = logging.getLogger("bollywood_pipeline")
config = load_config(Path("pipeline_config.yaml"))

SINGER_NAMES = [profile.name for profile in config.singers.values()]
if not SINGER_NAMES:
    SINGER_NAMES = ["Arijit Singh"]

_current_lyrics: Optional[StructuredLyrics] = None
_current_output_dir: Optional[Path] = None


def step1_generate_lyrics(mood: str) -> Tuple[str, str, str]:
    """Step 1: Generate lyrics from mood."""
    global _current_lyrics, _current_output_dir

    try:
        validate_mood(mood)
    except ValidationError as e:
        return "", f"❌ {e}", mood

    try:
        lyrics_gen = LyricsGenerator(
            ollama_host=config.ollama_host,
            model=config.ollama_model,
            timeout=config.ollama_timeout,
        )

        start = time.time()
        structured_lyrics = lyrics_gen.generate(mood)
        elapsed = time.time() - start

        _current_lyrics = structured_lyrics
        _current_output_dir = create_output_dir(config.output_dir, mood)

        lyrics_path = _current_output_dir / "lyrics.txt"
        lyrics_path.write_text(structured_lyrics.raw_text, encoding="utf-8")

        status = (
            f"✅ Lyrics generated in {elapsed:.1f}s | "
            f"Tempo: {structured_lyrics.tempo} | "
            f"Sections: {len(structured_lyrics.sections)}"
        )
        return structured_lyrics.raw_text, status, mood

    except PipelineError as e:
        return "", f"❌ {e}", mood
    except Exception as e:
        return "", f"❌ Unexpected error: {e}", mood


def step2_synthesize_vocals(singer_name: str, mood: str) -> Tuple[Optional[str], str]:
    """Step 2: Synthesize vocals with DiffSinger (not yet implemented)."""
    if _current_lyrics is None:
        return None, "❌ Generate lyrics first (Step 1)"

    return None, "⚠️ DiffSinger voice synthesis not yet implemented. See tasks.md for progress."


def step3_generate_beat_and_mix(mood: str, output_format: str) -> Tuple[Optional[str], str]:
    """Step 3: Generate beat and mix (requires vocals from Step 2)."""
    if _current_output_dir is None:
        return None, "❌ Generate lyrics first (Step 1)"

    vocals_path = _current_output_dir / "vocals.wav"
    if not vocals_path.exists():
        return None, "❌ Synthesize vocals first (Step 2)"

    return None, "⚠️ Full pipeline not yet available. DiffSinger integration in progress."


# ─── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="🎵 Bollywood Song Generator", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🎵 Bollywood Song Generator")
    gr.Markdown("Transform a mood into a complete Bollywood song — lyrics, singing, instrumentals, and mastering.")

    mood_state = gr.State("")

    with gr.Group():
        gr.Markdown("## Step 1: Generate Lyrics")
        with gr.Row():
            mood_input = gr.Textbox(
                label="Mood / Feeling",
                placeholder="e.g., romantic monsoon, heartbreak, celebration...",
                scale=4,
            )
            generate_btn = gr.Button("🎤 Generate Lyrics", variant="primary", scale=1)
        lyrics_status = gr.Markdown("")
        lyrics_output = gr.Textbox(label="Generated Lyrics (Hindi)", lines=15, interactive=False)

    with gr.Group():
        gr.Markdown("## Step 2: Choose Singer & Synthesize")
        with gr.Row():
            singer_dropdown = gr.Dropdown(
                choices=SINGER_NAMES,
                value=SINGER_NAMES[0] if SINGER_NAMES else None,
                label="Singer Voice",
                scale=3,
            )
            synthesize_btn = gr.Button("🎙️ Synthesize Vocals", variant="primary", scale=1)
        vocals_status = gr.Markdown("")
        vocals_audio = gr.Audio(label="Vocals Preview", type="filepath")

    with gr.Group():
        gr.Markdown("## Step 3: Generate Beat & Final Mix")
        with gr.Row():
            format_dropdown = gr.Dropdown(choices=["wav", "mp3"], value="wav", label="Output Format", scale=2)
            mix_btn = gr.Button("🎶 Generate Beat & Mix", variant="primary", scale=1)
        mix_status = gr.Markdown("")
        final_audio = gr.Audio(label="🎵 Final Song", type="filepath")

    generate_btn.click(fn=step1_generate_lyrics, inputs=[mood_input], outputs=[lyrics_output, lyrics_status, mood_state])
    synthesize_btn.click(fn=step2_synthesize_vocals, inputs=[singer_dropdown, mood_state], outputs=[vocals_audio, vocals_status])
    mix_btn.click(fn=step3_generate_beat_and_mix, inputs=[mood_state, format_dropdown], outputs=[final_audio, mix_status])

if __name__ == "__main__":
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)
