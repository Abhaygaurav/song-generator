"""Gradio Web UI for the Bollywood Song Generator.

Step-by-step interactive flow:
1. Enter mood → generate lyrics
2. Review lyrics → pick a singer → synthesize vocals
3. Generate beat → mix → play final song
"""

import logging
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

from src.config import load_config
from src.exceptions import PipelineError, ValidationError
from src.lyrics_generator import LyricsGenerator, StructuredLyrics
from src.utils import create_output_dir, get_audio_duration, setup_logging, stage_timer
from src.validators import validate_mood

# Initialize
setup_logging()
logger = logging.getLogger("bollywood_pipeline")
config = load_config(Path("pipeline_config.yaml"))

# Get available singers from config
SINGER_NAMES = [profile.name for profile in config.singers.values()]
if not SINGER_NAMES:
    SINGER_NAMES = ["Arijit Singh"]

# State holders
_current_lyrics: Optional[StructuredLyrics] = None
_current_output_dir: Optional[Path] = None
_config_dir = Path("pipeline_config.yaml").resolve().parent


def step1_generate_lyrics(mood: str) -> Tuple[str, str, str]:
    """Step 1: Generate lyrics from mood.
    
    Returns: (lyrics_text, status_message, mood_for_state)
    """
    global _current_lyrics, _current_output_dir

    # Validate
    try:
        validate_mood(mood)
    except ValidationError as e:
        return "", f"❌ {e}", mood

    # Generate lyrics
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

        # Save lyrics
        lyrics_path = _current_output_dir / "lyrics.txt"
        lyrics_path.write_text(structured_lyrics.raw_text, encoding="utf-8")

        status = f"✅ Lyrics generated in {elapsed:.1f}s | Tempo: {structured_lyrics.tempo} | Sections: {len(structured_lyrics.sections)}"
        return structured_lyrics.raw_text, status, mood

    except PipelineError as e:
        return "", f"❌ {e}", mood
    except Exception as e:
        return "", f"❌ Unexpected error: {e}", mood


def step2_synthesize_vocals(singer_name: str, mood: str) -> Tuple[Optional[str], str]:
    """Step 2: Synthesize vocals with chosen singer.
    
    Returns: (vocals_audio_path, status_message)
    """
    global _current_lyrics, _current_output_dir

    if _current_lyrics is None:
        return None, "❌ Generate lyrics first (Step 1)"

    if not singer_name:
        return None, "❌ Please select a singer"

    try:
        # Lazy import to avoid loading GPT-SoVITS until needed
        from src.voice_synthesizer import SingerProfile, VoiceSynthesizer

        # Resolve singer profile
        singer_key = singer_name.lower()
        if singer_key not in config.singers:
            available = ", ".join(SINGER_NAMES)
            return None, f"❌ Singer '{singer_name}' not found. Available: {available}"

        singer_config = config.singers[singer_key]
        
        # Resolve reference audio path
        ref_path = singer_config.reference_audio_path
        if not ref_path.is_absolute():
            ref_path = _config_dir / ref_path

        vs_singer = SingerProfile(
            name=singer_config.name,
            reference_audio_path=ref_path,
            model_version=singer_config.model_version,
            custom_weights_path=singer_config.custom_weights_path,
            reference_text=singer_config.reference_text,
        )

        start = time.time()
        voice_synth = VoiceSynthesizer(
            gpt_sovits_root=config.gpt_sovits_root,
            device=config.gpt_sovits_device,
        )
        vocals_temp = voice_synth.synthesize(_current_lyrics, vs_singer)
        elapsed = time.time() - start

        # Copy to output dir
        vocals_path = _current_output_dir / "vocals.wav"
        shutil.copy2(str(vocals_temp), str(vocals_path))

        status = f"✅ Vocals synthesized in {elapsed:.1f}s | Singer: {singer_name}"
        return str(vocals_path), status

    except PipelineError as e:
        return None, f"❌ {e}"
    except Exception as e:
        return None, f"❌ Voice synthesis failed: {e}"


def step3_generate_beat_and_mix(mood: str, output_format: str) -> Tuple[Optional[str], str]:
    """Step 3: Generate beat and mix everything.
    
    Returns: (final_audio_path, status_message)
    """
    global _current_output_dir

    if _current_output_dir is None:
        return None, "❌ Generate lyrics first (Step 1)"

    vocals_path = _current_output_dir / "vocals.wav"
    if not vocals_path.exists():
        return None, "❌ Synthesize vocals first (Step 2)"

    try:
        from src.audio_mixer import AudioMixer, MixConfig as AudioMixConfig
        from src.beat_generator import BeatGenerator

        start = time.time()

        # Generate beat
        beat_gen = BeatGenerator(model_name=config.beat_model)
        vocal_duration = get_audio_duration(vocals_path)
        beat_temp = beat_gen.generate(mood=mood, vocal_duration=vocal_duration)

        beat_path = _current_output_dir / "beat.wav"
        shutil.copy2(str(beat_temp), str(beat_path))
        beat_elapsed = time.time() - start

        # Mix
        mix_start = time.time()
        mix_cfg = AudioMixConfig(
            instrumental_gain_db=config.mix_config.instrumental_gain_db,
            intro_offset_ms=config.mix_config.intro_offset_ms,
            outro_duration_s=config.mix_config.outro_duration_s,
            fade_in_ms=config.mix_config.fade_in_ms,
            fade_out_ms=config.mix_config.fade_out_ms,
            target_lufs=config.mix_config.target_lufs,
            output_format=output_format,
            mp3_bitrate=config.mix_config.mp3_bitrate,
        )
        mixer = AudioMixer(mix_config=mix_cfg)

        ext = ".mp3" if output_format == "mp3" else ".wav"
        final_path = _current_output_dir / f"final_mix{ext}"
        mixer.mix(vocals_path=vocals_path, beat_path=beat_path, output_path=final_path)
        mix_elapsed = time.time() - mix_start

        total = time.time() - start
        status = f"✅ Done! Beat: {beat_elapsed:.1f}s | Mix: {mix_elapsed:.1f}s | Total: {total:.1f}s"
        return str(final_path), status

    except PipelineError as e:
        return None, f"❌ {e}"
    except Exception as e:
        return None, f"❌ Beat/Mix failed: {e}"


# ─── Build Gradio UI ───────────────────────────────────────────────────────────

with gr.Blocks(
    title="🎵 Bollywood Song Generator",
    theme=gr.themes.Soft(),
) as app:
    gr.Markdown("# 🎵 Bollywood Song Generator")
    gr.Markdown("Transform a mood into a complete Bollywood song — lyrics, singing, instrumentals, and mastering.")

    # Shared state
    mood_state = gr.State("")

    # ── Step 1: Lyrics ──
    with gr.Group():
        gr.Markdown("## Step 1: Generate Lyrics")
        with gr.Row():
            mood_input = gr.Textbox(
                label="Mood / Feeling",
                placeholder="e.g., romantic monsoon, heartbreak, celebration, sad rainy night...",
                scale=4,
            )
            generate_btn = gr.Button("🎤 Generate Lyrics", variant="primary", scale=1)
        
        lyrics_status = gr.Markdown("")
        lyrics_output = gr.Textbox(
            label="Generated Lyrics (Hindi)",
            lines=15,
            interactive=False,
        )

    # ── Step 2: Voice ──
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

    # ── Step 3: Beat + Mix ──
    with gr.Group():
        gr.Markdown("## Step 3: Generate Beat & Final Mix")
        with gr.Row():
            format_dropdown = gr.Dropdown(
                choices=["wav", "mp3"],
                value="wav",
                label="Output Format",
                scale=2,
            )
            mix_btn = gr.Button("🎶 Generate Beat & Mix", variant="primary", scale=1)
        
        mix_status = gr.Markdown("")
        final_audio = gr.Audio(label="🎵 Final Song", type="filepath")

    # ── Wiring ──
    generate_btn.click(
        fn=step1_generate_lyrics,
        inputs=[mood_input],
        outputs=[lyrics_output, lyrics_status, mood_state],
    )

    synthesize_btn.click(
        fn=step2_synthesize_vocals,
        inputs=[singer_dropdown, mood_state],
        outputs=[vocals_audio, vocals_status],
    )

    mix_btn.click(
        fn=step3_generate_beat_and_mix,
        inputs=[mood_state, format_dropdown],
        outputs=[final_audio, mix_status],
    )


if __name__ == "__main__":
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)
