# Bollywood Song Generator

End-to-end AI pipeline: mood description → fully produced Bollywood song. Lyrics, singing, instrumentals, mastering — all local on Apple Silicon, zero paid APIs.

```bash
python run_pipeline.py "romantic monsoon"
```

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                           Pipeline Orchestrator                                    │
│               (health checks, validation, staging, error propagation)              │
└───┬──────────┬──────────────┬────────────┬────────────┬───────────┬──────────────┘
    │          │              │            │            │           │
    ▼          ▼              ▼            ▼            ▼           ▼
┌────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│Musical │ │  Lyrics  │ │   MIDI   │ │DiffSinger│ │MusicGen  │ │Alignment │
│  Grid  │ │Generator │ │ Melody   │ │  Voice   │ │ Melody   │ │  Layer   │
│        │ │+ Meter   │ │Generator │ │Synthesis │ │  Beat    │ │(librosa) │
│        │ │Validator │ │          │ │          │ │Generator │ │          │
└────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘
    │          │              │            │            │           │
    ▼          ▼              ▼            ▼            ▼           ▼
 BPM/Key    Lyrics +      MIDI file     Vocal WAV    Beat WAV    Aligned
 + Scale    syllable      (notes,       44.1kHz      32kHz       Beat WAV
            counts        durations)
```

**Data flow:**
```
mood string
  → Musical Grid: derive BPM (60-180), key signature, scale from mood keywords
  → Lyrics Generator + Meter Validator:
      generate lyrics via Ollama/Qwen
      per-line: phonemize → count syllables → reject/re-prompt if outside target (max 5 retries)
  → MIDI Melody Generator:
      1 note per syllable, locked to BPM grid
      pitches constrained to scale/raga, max P5 interval, within vocal range
  → DiffSinger (Singing Voice Synthesis):
      input: phonemes (Hindi Phonemizer) + MIDI note sequence
      output: actual singing at 44.1kHz with pitch contour matching MIDI
  → MusicGen-Melody Beat Generator:
      vocal track as melody_conditioning_audio
      text prompt includes BPM, key, Bollywood instruments
      beat generated AROUND the vocal rhythm/key
  → Alignment Layer (safety net):
      librosa: detect actual BPM/key of beat
      pyrubberband: time-stretch if drift > 5 BPM, pitch-shift if key conflict
  → Audio Mixer:
      resample → HPF 80Hz → compression 3:1 → overlay → limiter -1dBFS
      → fade in/out → LUFS -14 → export WAV 16-bit or MP3 320kbps
```

## Hard Problems

**Musical synchronization.** Vocals and beat share a common Musical Grid (BPM + key + scale) established at pipeline start. DiffSinger produces vocals locked to MIDI timing. MusicGen-Melody generates the beat conditioned on the vocal audio. Alignment layer corrects any residual drift via time-stretching and pitch-shifting.

**LLMs can't count syllables.** Meter Validator uses the Hindi Phonemizer to programmatically count vowel nuclei in each generated line. Lines outside target meter (derived from BPM) are rejected and re-prompted per-line, max 5 attempts.

**TTS is not singing.** Replaced GPT-SoVITS (TTS) with DiffSinger (SVS). DiffSinger takes phonemes + MIDI notes as input and produces actual sustained singing with pitch contour control. Voice cloning via speaker embeddings.

**Hindi phoneme gap.** Custom Devanagari-to-phoneme transliterator handling halant suppression, matra replacement, schwa deletion across U+0900-U+097F. Feeds both DiffSinger and the syllable counter.

**Procedural melody generation.** MIDI melodies generated algorithmically: pitches constrained to scale/raga, stepwise motion preferred (±1-2 semitones), max interval P5 (7 semitones), configurable vocal range per singer.

**Beat conditioned on vocals.** MusicGen-Melody receives the DiffSinger vocal output as melody conditioning audio, forcing the instrumental to follow the vocal's rhythm and key rather than generating blind.

## Usage

```bash
python run_pipeline.py "romantic monsoon"
python run_pipeline.py "heartbreak" --singer "Shreya Ghoshal"
python run_pipeline.py "celebration" --duration 60 --output-format mp3
```

Output:
```
output/20260719_143022_romantic_monsoon/
├── lyrics.txt          # Hindi lyrics with section markers + syllable counts
├── melody.mid          # MIDI melody (notes + durations on BPM grid)
├── vocals.wav          # DiffSinger singing (44.1kHz)
├── beat.wav            # MusicGen-Melody instrumental (32kHz)
├── beat_aligned.wav    # Post-alignment corrected beat
└── final_mix.wav       # Mastered output (44.1kHz, 16-bit)
```

Web UI: `python app.py` → `localhost:7860`

## Project Structure

```
src/
├── musical_grid.py           # Mood → BPM/key/scale derivation (frozen dataclass)
├── meter_validator.py        # Programmatic syllable counting via phonemizer
├── midi_melody_generator.py  # Procedural MIDI melody (1 note/syllable, scale-constrained)
├── diffsinger_synthesizer.py # DiffSinger SVS (phonemes + MIDI → singing)
├── alignment_layer.py        # librosa BPM/key detection + pyrubberband correction
├── pipeline.py               # Orchestrator — Grid → Lyrics → MIDI → Voice → Beat → Align → Mix
├── lyrics_generator.py       # Ollama client + per-line meter enforcement loop
├── beat_generator.py         # MusicGen-Melody with vocal conditioning + BPM/key in prompt
├── audio_mixer.py            # Pedalboard chain + pydub alignment + pyloudnorm
├── hindi_phonemizer.py       # Devanagari → ITRANS (full U+0900-U+097F)
├── config.py                 # YAML loader (DiffSinger config, singer profiles)
├── validators.py             # Input validation, audio checks, singer lookup
├── utils.py                  # Audio I/O, stage timing, output dir management
└── exceptions.py             # Structured error hierarchy with remediation hints
```

## Setup

```bash
conda create -n bollywood_pipeline python=3.10 -y && conda activate bollywood_pipeline
pip install -r requirements.txt
pip install audiocraft-mlx
ollama pull qwen2.5:7b-instruct && ollama serve
```

DiffSinger model weights, speaker embeddings, and singer profiles configured in `pipeline_config.yaml`.

## Testing

194+ tests. Unit + property-based (Hypothesis).

```bash
pytest tests/ -m "not integration" -v
```

Property tests cover: BPM range invariant, scale membership, syllable count determinism, meter acceptance range, MIDI note count = syllable count, MIDI pitch constraints, duration sums, max interval P5, MIDI serialization round-trip, beat prompt BPM/key/instruments, vocal range override, alignment time-stretch convergence.

## Stack

Ollama/Qwen 2.5 7B · DiffSinger (MPS) · MusicGen-Melody · librosa · pyrubberband · mido · Pedalboard · pydub · pyloudnorm · Hypothesis · Gradio
