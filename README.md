# Bollywood Song Generator

End-to-end AI pipeline: mood description → fully produced Bollywood song. Lyrics, singing, instrumentals, mastering — all local on Apple Silicon, zero paid APIs.

```bash
python run_pipeline.py "romantic monsoon"
```

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│                          Pipeline Orchestrator                              │
│                     (health checks, validation, staging)                    │
└──────┬─────────────────┬──────────────────┬─────────────────┬──────────────┘
       │                 │                  │                 │
       ▼                 ▼                  ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│   Ollama     │  │  GPT-SoVITS  │  │ MusicGen-MLX │  │  Pedalboard  │
│  Qwen 2.5   │  │     v4       │  │   (MLX)      │  │   + pydub    │
├──────────────┤  ├──────────────┤  ├──────────────┤  ├──────────────┤
│ Hindi lyrics │  │ Cloned voice │  │ Instrumental │  │  Mastered    │
│ w/ structure │  │   singing    │  │    beat      │  │  final mix   │
│              │  │              │  │              │  │              │
│ Mukhda +     │  │ 48kHz WAV    │  │ 32kHz WAV    │  │ 44.1kHz WAV  │
│ Antaras      │  │ per-section  │  │ tabla/sitar/ │  │ or 320k MP3  │
│ rhyme/meter  │  │ with silence │  │ harmonium    │  │              │
└──────────────┘  └──────┬───────┘  └──────────────┘  └──────────────┘
                         │
                  ┌──────┴───────┐
                  │    Hindi     │
                  │  Phonemizer  │
                  ├──────────────┤
                  │ Devanagari → │
                  │ ITRANS roman │
                  │ (schwa del,  │
                  │  halant,     │
                  │  matras)     │
                  └──────────────┘
```

**Data flow:**
```
mood string
  → Ollama generates structured Hindi lyrics (Mukhda + Antaras, 8-16 syllables/line)
  → Hindi Phonemizer transliterates Devanagari → romanized phonemes
  → GPT-SoVITS synthesizes each section separately (120s timeout/section, 500ms silence gaps)
  → MusicGen-MLX generates beat (duration = vocal_length + 5s, clamped 10-120s)
  → Audio Mixer:
      resample to 44.1kHz
      → HPF 80Hz on vocals
      → compression 3:1 @ -20dB
      → beat gain reduction (-6dB configurable)
      → beat looping if shorter than vocals
      → vocal offset alignment (2s intro)
      → overlay
      → limiter -1dBFS
      → fade in 500ms / fade out 3s
      → LUFS normalize to -14 (±1 LU)
      → export WAV 16-bit or MP3 320kbps
```

## Hard Problems

**GPT-SoVITS has no Hindi support.** Custom Devanagari-to-phoneme transliterator handling halant suppression, matra replacement, schwa deletion across the full Unicode block (U+0900-U+097F). Routes through the English frontend.

**GPT-SoVITS isn't designed for programmatic use.** Reverse-engineered TTS class invocation — sys.path manipulation, cwd switching before import (captures `os.getcwd()` at import time), MPS config, threaded inference with per-line timeouts.

**MusicGen doesn't know Bollywood.** Prompt construction layer enforcing ≥2 traditional instruments (tabla, sitar, dholak, harmonium, flute, strings) with mood-to-style mapping.

**Four models at different sample rates.** 48kHz vocals, 32kHz beats → resampled, processed through a full mastering chain, normalized to broadcast loudness standards.

## Usage

```bash
python run_pipeline.py "romantic monsoon"
python run_pipeline.py "heartbreak" --singer "Shreya Ghoshal"
python run_pipeline.py "celebration" --duration 60 --output-format mp3
```

Output:
```
output/20260719_143022_romantic_monsoon/
├── lyrics.txt
├── vocals.wav
├── beat.wav
└── final_mix.wav
```

Web UI: `python app.py` → `localhost:7860`

## Project Structure

```
src/
├── pipeline.py           # Orchestrator — sequential stages, health checks, error propagation
├── lyrics_generator.py   # Ollama client, retry logic, structure validation
├── voice_synthesizer.py  # GPT-SoVITS wrapper, per-section synthesis, threaded timeouts
├── hindi_phonemizer.py   # Devanagari → ITRANS (full U+0900-U+097F coverage)
├── beat_generator.py     # MusicGen-MLX, Bollywood prompt construction
├── audio_mixer.py        # Pedalboard chain + pydub alignment + pyloudnorm
├── config.py             # YAML loader with parse error locations
├── validators.py         # Input validation, audio file checks, singer lookup
├── utils.py              # Audio I/O, stage timing, output dir management
└── exceptions.py         # Structured error hierarchy with remediation hints
```

## Setup

```bash
conda create -n bollywood_pipeline python=3.10 -y && conda activate bollywood_pipeline
pip install -r requirements.txt && pip install audiocraft-mlx
ollama pull qwen2.5:7b-instruct && ollama serve
```

GPT-SoVITS pretrained models and reference audio (3-10s WAV per singer) configured in `pipeline_config.yaml`.

## Testing

194 tests. Unit + property-based (Hypothesis).

```bash
pytest tests/ -m "not integration" -v
```

Property tests cover: lyrics structure completeness, syllable range compliance, beat duration clamping, normalization bounds, fade monotonicity, LUFS targeting ±1 LU, case-insensitive singer matching, mood validation.

## Stack

Ollama/Qwen 2.5 7B · GPT-SoVITS v4 (MPS) · MusicGen-MLX · Pedalboard · pydub · pyloudnorm · Hypothesis · Gradio
