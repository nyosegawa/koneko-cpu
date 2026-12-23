# AGENTS.md

koneko-cpu runs the language model and audio decoder of Kitten-TTS 2 on the CPU alone. Its first target is
Muse's VM, where an agent will run it to speak for the people who use Muse.

## Decisions

- Measure text to WAV for one sentence and a short reply. Report token generation and audio separately.
- We wrote a runtime because the official C++ version, rebuilt for AVX-512, reached 0.24 times real time on Muse. The
  voice, the tokens and the decoder were all slow, and the decoder needs LibTorch.
- A token's time is the time to read the weights from memory: 374 MB of ternary weights, 27 MB of the output layer and
  about 50 MB of keys and values. So fewer bytes count for more than fewer operations, and sentences share each pass.
- The output layer covers the 6,572 speech tokens and markers, not the 158,241 of the vocabulary.
- The language model shares a saved voice KV cache across sentences. The CLI prepares the decoder once per request. The server prepares both once per voice at startup.
- A result must not depend on the thread count, on the other sentences, or on guessing ahead: compare to the bit.
- More threads can be slower. On Muse, 07deb02 took 33 ms a token on 1 thread and 41 on 2. The tuner therefore times
  the passes and keeps the fastest count, and a waiting thread sleeps after 200 µs to save the CPU quota.
- No external dependency, and no weights, voices or generated audio in the repository.
- The model's license forbids training or distilling other models with it or its output, so no trained draft model. It
  gives no right to KittenML's names, so none of ours contains them.

## Layout

- `tools/generate.py`: the command. It builds the prompts (`tokenizer.py`) and runs the engine, `tools/main.cpp`.
- `tools/convert.py` packs S3Gen matrices as BF16 and precomputes the three MeanFlow time offsets.
  `src/audio/audio.cpp` loads them, `flow.cpp` predicts mel frames and
  `vocoder.cpp` renders them. `ops.h` exposes shared products, layer normalization, attention and 16-point STFT.
  The decoder shares the speaker vector and prompt through the first Q/K/V projections within a request.
- `tools/clone.py` reads a WAV and writes a voice. `tools/convert_voice.py` exports the weights and analysis filters.
  `src/clone/` reads one layer at a time, resamples the recording and runs S3, CAMPPlus and XVectorSincNet.
- `src/generate.cpp`: the sentences of a request, from prefill to the last token. `src/sampling.cpp`: the choice of a
  token, as the official "stable" settings make it, but with a limit on silence (`pause`). `src/tuner.h`: the thread count.
- `src/model.cpp`: one pass through the 28 layers. `src/linear.cpp`: packs a ternary matrix. `src/voice.cpp`: the voice
  file; raise the version in its header when the cache's layout or values change.
- `src/kernels/`: `plain.cpp` is the reference. `simd.h` holds the vector code that `avx512.cpp`, `avx2.cpp` and
  `arm.cpp` (built as `dotprod` and `neon`) complete with their operations. `KONEKO_KERNELS=<name>` forces a set.
- `src/gguf.cpp`, `pages.cpp`, `parallel.cpp`, `cores.cpp`: the file, huge pages, the thread pool, the CPUs.
- `tests/`, `bench/`, and `bench/upstream/`: patches and a script for the official version.
- `tools/setup.py` verifies fixed revisions and byte ranges using `download.py`. `bench/filters.py` reproduces
  the fixed analysis table from impulses, windows and filter banks. Do not put learned filters in it.
- `tools/serve.py` handles HTTP. `engine.py` owns the two workers and drains pending responses on disconnect.
  `src/mapping.h` maps the decoder directly and the packed LM matrices from temporary files. Release mapped pages
  only between replies. `tools/text.py` handles skipped characters and recognizes expression controls.

## Test

```sh
cmake -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
KONEKO_KERNELS=avx2 build/kernels-check      # each set the CPU runs
python3 tests/isa-audit.py build/koneko-cpu  # Linux: no set's instructions outside its file
```

Compare with the official version after any change to the model, the kernels or the sampling. Build
kitten-tts-2-cpp 2b9912e with `bench/upstream/speech-tokens-only.patch`. `$upstream` is its executable, `$srcdir` its
source and `$assets` the model's directory.

```sh
python3 tests/reference.py "$upstream" "$assets" build/ref  # once: ids and scores in three languages
python3 tests/check.py "$assets" build/ref                  # scores, batches, threads, guessing ahead
c++ -std=c++17 -I"$srcdir/tools/kitten-tts" -I"$srcdir/vendor/nlohmann" -Isrc \
  tests/sampling.cpp src/sampling.cpp -o build/sampling-check
build/sampling-check "$assets/config.json" build/ref/*.f32
```

A change of rounding is allowed when it is stated and stays near the largest error (0.66), the RMS error (0.079) and the
agreement (196 of 199) of the EPYC. For a lossy change, compare transcripts from the same codes with both decoders.

To find the layer where a difference starts, add `bench/upstream/layers.patch`, run the same sentence with
`REF_LAYERS=<file>` there (`--threads 8 --max-tokens 1`) and `KONEKO_LAYERS=<file>` here, without `--cache`, and give
both files to `tests/layers.py`.

The full S3Gen decoder uses 512 encoder channels. It reads the acoustic prompt length from the voice.
Use `clone.py --prompt-seconds` (1–10, default 6) and `--steps` on generate and serve (1 or 2, default 1).
Check each encoder stage, each of the 14 estimator blocks per step and the final mel with identical noise.
For changes in precision compare CPP and speaker cosine on the same codes as well as transcripts.
The vocoder comparison isolates HiFT by matching both its mel input and its BF16 weights.

For audio and server tests, run `python3 tools/setup.py "$assets" --voices --clone`. Use a report from the command above
or a generated sentence. The reference requires kittenml 0.9.9, PyTorch and NumPy. Run the reference and check
with matching `--steps` for both step counts. `KONEKO_AUDIO_F32=1` disables BF16 input rounding on AVX-512.
Use `--voice-file` and `--voice` on both reference and check for an external voice.

```sh
python3 tests/audio_reference.py "$assets" build/ref/en.json build/stages
python3 tests/audio_check.py "$assets" build/ref/en.json build/stages
python3 tests/audio_vocoder.py "$assets" build/ref/en.json build/stages  # the tight check of the vocoder
python3 tests/audio_batch.py "$assets"
python3 tests/recovery.py "$assets"
python3 bench/audio.py "$upstream" "$assets" build/ref/en.json  # Linux, inside the same taskset as below
```

For cloning references, use kittenml 0.9.9 and the local snapshot pinned in tools/download.py. Only the reference step needs the
official networks. The check replays intermediate tensors, then starts again from the WAV.

```sh
python3 tests/clone_wav.py
python3 tests/clone_reference.py "$snapshot" "$wav" build/voice-ref
python3 tests/clone_check.py "$assets/voice.bin" "$wav" build/voice-ref
python3 tests/serve.py "$assets" first
python3 tests/serve.py "$assets" overlap 2
```

## Measure

- Muse decides. Its VM has 4 vCPUs but about 1.4 CPUs of work, and little free memory (0.8 GB available in one run). The
  host varies: EPYC 9D25 and 9D64 so far. On the 9D64 the arithmetic, not the memory, set the pace. Only the maintainer
  can run something there: hand over `git archive` and ask for `python3 bench/muse.py <assets>`.
- An EC2 `c8a.xlarge` in Tokyo comes closest: 2 threads on separate cores (`lscpu -e`), under `CPUQuota=150%` and
  without. Its memory is faster than Muse's, so also run `probe 600 0 2` on the other two cores as a competing reader.
- Run a change and its baseline alternately on one boot, 3 rounds or more, and compare medians. Run nothing else.

```sh
sudo systemd-run --scope -q -p CPUQuota=150% runuser -u "$(id -un)" -- taskset -c 0,1 \
  python3 bench/measure.py "$upstream" "$assets" build/ref build/bench.kv
```

## Code

- Comments are English and few: a quirk and the failure it causes, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of what it does. `.clang-format` gives the C++ style.
- No fallback that hides itself. A failing test points to a defect, never to a change of wording or of a value.
- `docs/` holds the README's images only. README.md says what a user needs.

## Next

1. On Muse, measure a prepared server with `python3 bench/reply.py "$assets"`. Compare first and overlap on
   several hosts. Use `--memory` separately for peak RSS. Check playback gaps on short openings.
2. Compare mixed scripts and long clauses by transcript, pause lengths and listening before
   expanding the frontend or splitting a sentence automatically.
3. Try faster ternary products on Zen 4 hosts and compare the same tokens on all available kernels.
