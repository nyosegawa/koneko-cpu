<p align="center"><img src="docs/images/banner.png" alt="koneko-cpu" width="768"></p>

[日本語](README.ja.md) · [Install](#install) · [Make a voice](#make-a-voice) · [Server](#server) · [Speed](#speed)

koneko-cpu reads text aloud with [Kitten-TTS 2](https://huggingface.co/KittenML/kitten-tts-2) on a CPU. It writes 24 kHz mono WAV files or streams a reply one sentence at a time. Use a supplied voice, a JSON voice you already have, or a recording you have permission to use.

## Install

Use Python 3.9 or later. Setup and inference use only the standard library and the included executables. Choose the matching archive from [Releases](https://github.com/nyosegawa/koneko-cpu/releases), check it against SHA256SUMS and extract it. Linux x64 and arm64 require glibc 2.34 or later. Apple silicon requires macOS 11 or later. Run commands inside the extracted `koneko-cpu` directory.

For a source checkout or if the archive is unavailable, build with CMake 3.20+ and a C++17 compiler.

```sh
cmake -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### Speak with a voice you already have

```sh
python3 tools/setup.py data
python3 tools/generate.py --assets data --voice-file speaker.json --threads 2 \
  --text "I made some tea for you." --wav hello.wav --output result.json
```

### Try a supplied voice

```sh
python3 tools/setup.py data --voices
python3 tools/generate.py --assets data --voice Bella --cache bella.kv --threads 2 \
  --text "That sounds like a really long day." --wav first.wav \
  --text "Do you want to talk about it?" --wav second.wav --output result.json
```

Setup fetches pinned Hugging Face revisions and checks byte counts and SHA-256, including the selected tensor ranges for cloning. It retries interrupted transfers and removes its temporary inputs. Rerun it after an interruption or to add options. Existing verified assets are reused.

| Installation | Download | Installed assets |
|---|---:|---:|
| Existing voice JSON | 1,341 MB | 1,349 MB |
| With `--clone` | 1,884 MB | 1,903 MB |
| Add `--voices` to either | +41 MB | +41 MB |

These are decimal MB. Allow about 1.7 GB during setup or 2.6 GB with cloning. The server also uses about 410 MB of temporary disk space while running. The JSON, KV cache and output files are separate.

## Make a voice

Get the speaker's consent first. Provide the exact transcript and 1–120 seconds of one clear speaker in mono or stereo WAV (16-bit or 24-bit PCM or floating point). The language model uses the whole recording. The decoder uses the first four seconds, repeating short audio. Keep the recording, voice and cache private.

```sh
python3 tools/setup.py data --clone
python3 tools/clone.py recording.wav --weights data/voice.bin --threads 2 \
  --transcript "These are the words in my recording." --output speaker.json
```

Use the first speaking example to check the result. You can move just the JSON to another host with the base installation. A voice contains `transcript`, `reference_tokens`, `speaker`, `prompt_token`, `prompt_feat` and `embedding`. For a map of named voices, also pass `--voice NAME`.

The voice speaks languages other than the recording's. From a Japanese recording, English, Spanish and Korean came out clearly, but Chinese did not: Whisper Base misread 95% of the characters. For such a pair, take the pronunciation from a supplied voice of the language to speak. The sound of the voice still comes from the recording, and Chinese errors fell to about 10%.

```sh
python3 tools/setup.py data --clone --voices
python3 tools/clone.py recording.wav --weights data/voice.bin --transcript "..." --output speaker-zh.json \
  --read-like ChineseNewsCctv --voices data/cpp/student_w4/voices.json
```

## Server

```sh
python3 tools/serve.py --assets data --add-voice narrator=speaker.json --threads 2 --port 8765
```

Repeat `--add-voice` for more voices. Use `--add-voice Bella` with the supplied collection. The server loads the weights and prepares each voice's KV cache and decoder before it listens. It binds only to loopback, queues connections and handles one request at a time. Stop it with SIGTERM. Use `--ram` if the asset directory is read-only or you prefer private memory for packed weights.

```sh
base=http://127.0.0.1:8765
curl -fsS "$base/health"
curl -fsS "$base/v1/audio/speech" -H 'Content-Type: application/json' \
  -d '{"input":"Come and sit with me.","voice":"narrator","seed":1,"response_format":"wav"}' -o reply.wav
curl -fsSN "$base/v1/audio/reply" -H 'Content-Type: application/json' \
  -d '{"input":["I made some tea.","Come and sit with me."],"voice":"narrator"}' > reply.ndjson
```

- `GET /health` returns status and voice names. Requests wait behind ongoing synthesis.
- `POST /v1/audio/speech` accepts a string in `input`. It returns binary WAV or signed little-endian 16-bit mono PCM. Headers include `X-Sample-Rate`, `X-Seed`, `X-Retries` and a JSON array in `X-Skipped`.
- `POST /v1/audio/reply` accepts 1–32 strings in `input`. Read one NDJSON line per completed sentence, in order. Decode `audio` from base64 as a separate WAV or PCM buffer. Each line includes zero-based `index`, `sample_rate`, `seed`, `retries` and `skipped`.
- Both take optional `voice` (first registered), `seed` (1, integer from 0 to 2147483647) and `response_format` (`wav` or `pcm`, default `wav`). Send Content-Length, at most 64 KiB per body and 380 characters per sentence. Errors return JSON with `error`. After streaming starts, a final error line gives the failed index. Check the sentence count in case of disconnect.

## Text and languages

The 115 supplied voices cover Arabic, Chinese, Dutch, English, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish and Turkish. We checked transcripts in English, Spanish and Chinese and ran a small Korean example. The other languages have not been evaluated here.

Send one short sentence at a time. Whitespace is collapsed. Digits, letter units like km, and Latin words inside Korean or Chinese remain as written. Spell out numbers and units for predictable pronunciation. The frontend skips ASCII links starting with http://, https:// or www., emoji and most Unicode symbols and control characters. It reports omissions and rejects input with no remaining letters or numbers. The byte tokenizer can encode text even when the model will mispronounce it.

The official Python 0.9.9 frontend recognizes the following controls. This runtime inserts the same `{emo: 1}` prefix when it detects them. There is no free-form instructions field. With one cloned voice in four languages, `[joyful]` and six other tags changed pitch, loudness and length no more than another seed did, so do not count on them.

- Start with `[joyful]` or use mundane, nervous, tender, angry, excited, stern, sad, contemplative or surprised inside the brackets.
- Use inline `<pause>`, `<sigh>`, `<gasp>`, `<laugh>`, `<giggle>`, `<sob>`, `<scoff>`, `<growl>`, `<um>` or `<gulp>`. Emphasize up to 80 characters with `(((these words)))`.

## CLI results

Repeat `--text` and `--wav` together up to 32 times. Omit WAV paths for tokens alone. Use one `--cache` file per voice, model and CPU kernel. The CLI times the first passes to choose a thread count unless you set `--threads`. On the same build and kernel, changing threads or batch order preserves the result for a fixed seed.

Read `chunks` in the JSON report. Check `terminated`, `failure` and `skipped` before playback. The official sampler can fall silent and stay so. This runtime allows at most 12 codes of silence among 24 (about half a second), which also shortens longer pauses. A sentence that still repeats silence or runs past its estimated length gets up to three retries with new seeds. Check `seed`, `retries` and `discarded`. Slow speech can trigger retries. The explicit `--max-tokens` cap (default 1000) can truncate any attempt. Greedy decoding, forced tokens and full prompts bypass retries. Use `python3 tools/generate.py --help` for advanced options.

## Speed

On Muse (EPYC 9D25, 2 threads, 718 MB available), the earlier CLI with a saved voice took 6.61 s for 5.64 s of audio and 10.83 s for 14.36 s across three sentences. The decoder alone took 1.67 s for 132 codes versus 6.5 s for the official decoder. Server latency on Muse remains unmeasured.

On EC2 c8a.xlarge, the same three English sentences lasted 5.64, 5.20 and 3.52 s. These are median seconds from launch or HTTP request to each complete WAV over three runs with Bella, seed 1 and two threads on separate cores. Server times exclude startup (median 1.06 s at 150% for the default schedule).

| CPU quota and memory limit | First | Second | Third |
|---|---:|---:|---:|
| Prior CLI, saved voice, 150%, 1 GiB | 3.19 | 3.79 | 4.19 |
| Server, 150%, 1 GiB | 2.37 | 4.72 | 5.12 |
| Server, 140%, 768 MiB | 2.54 | 5.07 | 5.50 |

The server starts with one sentence and batches the rest in groups of up to three. At 150%, overlapping the first decode with later generation delayed the first WAV to 3.11 s. In this example both later sentences arrived before the first finished playing. Short openings or retries can leave gaps. With one voice at 150%, summed RSS of the server and both workers peaked at 1,006 MiB sampled every 20 ms and fell to 132 MiB idle. RSS includes reclaimable file mappings.

## Accuracy

Across 199 positions in English, Spanish and Chinese, the most likely token matched the official version at 196 positions on EPYC and 193 on Apple M5. With identical noise and 132 codes, the predicted mel frames differed by about 0.6%. Whisper Base transcripts matched between official and EPYC decoders on 25 of 30 pairs after removing punctuation, spacing and case. Both made mistakes. For one 14.36 s recording, all 359 reference and 100 prompt codes matched the Python encoder. These checks do not establish voice likeness or naturalness.

## License

The code uses [Apache 2.0](LICENSE). See [NOTICE](NOTICE) and [LICENSE.upstream](LICENSE.upstream) for third-party material. This project is unofficial and has no affiliation with KittenML. Weights and voices are downloaded separately. Review the [Stellon Labs Community License](https://huggingface.co/KittenML/kitten-tts-2/blob/c93cb7c271baa51d9ae8204d5277988906f235a2/LICENSE.md) before use, especially for commercial use and distribution. Do not train or distill another model with the model or its outputs.
