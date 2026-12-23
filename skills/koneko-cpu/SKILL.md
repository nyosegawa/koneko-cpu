---
name: koneko-cpu
description: Install and use koneko-cpu on Muse or a CPU host to narrate multilingual text, make a voice from a recording, or stream replies. Use for koneko-cpu, Kitten-TTS 2, and Muse requests such as この声で英語を読み上げて or 韓国語で返事を音声にして. Exclude transcription, music, runtime development, and requests specifically for another engine.
---

# Speak with koneko-cpu

Keep the installation, models and private voice files under the user's persistent home on Muse. Reuse a working installation. Choose new output names so earlier recordings and voices survive.

## Install

From the [latest release](https://github.com/nyosegawa/koneko-cpu/releases/latest), download the archive for the host and verify its SHA-256 against SHA256SUMS before extraction. On Muse with Linux x86-64, run these commands in a fresh directory under the home directory.

```sh
base=https://github.com/nyosegawa/koneko-cpu/releases/latest/download
file=koneko-cpu-linux-x64.tar.gz
curl -fLO "$base/$file" && curl -fLO "$base/SHA256SUMS" &&
  grep "  $file$" SHA256SUMS | sha256sum -c - && tar -xzf "$file"
cd koneko-cpu
```

Run all tools from the extracted directory. If a release is unavailable, use the source build in README.md. Tell the user the size before downloading. Python 3.9+ needs no extra packages.

- For an existing JSON voice, run `python3 tools/setup.py data` once (1.57 GB).
- For an official voice such as Bella, add `--voices` (97 MB extra). Use this when the user leaves the choice open.
- For a recording, add `--clone` (543 MB extra). Use the speaker's own recording with consent. Keep the WAV, transcript, JSON and caches private. Do not train or distill another model with the model or its outputs.

## Make and check a voice

Use one clear speaker in 1–120 seconds of mono or stereo WAV and the exact words spoken. Ask for missing words or consent when necessary. A style description alone cannot create a voice.

A voice can speak another language than its recording. To speak Chinese from a recording that is not in Chinese, also run setup with `--voices` and add `--read-like ChineseNewsCctv --voices data/cpp/default/voices.json` to `clone.py`. Check pronunciation by listening.

```sh
python3 tools/clone.py recording.wav --weights data/voice.bin --threads 2 \
  --transcript "$transcript" --output speaker.json
python3 tools/generate.py --assets data --voice-file speaker.json --threads 2 \
  --text "I made some tea for you." --wav preview.wav --output result.json
```

By default, `clone.py` saves the first six seconds for S3Gen and repeats short recordings. Use `--prompt-seconds N` (1–10) when making a voice to change that duration. Synthesis uses the length in the JSON. Both `generate.py` and `serve.py` run one MeanFlow step by default. Try `--steps 2` for a listening comparison. Longer prompts and two steps take more time.

Substitute the requested text. For Bella, replace `--voice-file speaker.json` with `--voice Bella`. For repeated CLI calls use a distinct `--cache` path for each voice. Spell out numbers and units in the target language and remove links. Keep one short sentence per input. See README.md for the supported expression tags.

Before delivery, check each result in `chunks` for termination, a nonempty token sequence, skipped text, and any `failure`. If synthesis failed, try a shorter sentence or a new seed and report any words omitted. Verify the WAV has audio and offer the preview for the user's judgment.

## Stream a reply

Reuse the local service if its health response includes the intended voice and it was started with the correct file. Otherwise start one instance on a free port, keep its PID and verify readiness. On Muse a background job may stop at the end of a turn.

```sh
python3 tools/serve.py --assets data --add-voice narrator=speaker.json --port 8765 --threads 2
```

Check `GET /health` at `http://127.0.0.1:8765`. POST JSON to `/v1/audio/reply` with `{"voice":"narrator","input":["Hello.","How are you?"]}`. Decode each NDJSON line's base64 `audio` into a separate WAV in index order as soon as it arrives. Check for errors and missing sentences. For one WAV use `/v1/audio/speech` with a string input and save the response body directly. Stop only your own server with SIGTERM when it is no longer needed.
