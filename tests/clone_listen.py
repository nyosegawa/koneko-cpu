"""Compare pairs named <language>-{python,native}.wav with a local Whisper model and speaker encoder."""
from pathlib import Path
import sys

import librosa
import numpy as np
import torch
from kittenml.kittentts2.speaker import SpeakerEncoder
from transformers import WhisperForConditionalGeneration, WhisperProcessor


@torch.inference_mode()
def compare(model, reference, dest):
    enc = SpeakerEncoder(model / "speaker/model.safetensors", device="cpu")
    source = enc(reference)
    name = "openai/whisper-base"
    processor = WhisperProcessor.from_pretrained(name, local_files_only=True)
    asr = WhisperForConditionalGeneration.from_pretrained(name, local_files_only=True).eval()
    for lang in ("en", "es", "zh", "ko"):
        vectors = []
        for variant in ("python", "native"):
            path = dest / f"{lang}-{variant}.wav"
            vectors.append(enc(path))
            audio = librosa.load(path, sr=16000)[0]
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            tokens = asr.generate(inputs.input_features, attention_mask=inputs.attention_mask,
                                  language=lang, task="transcribe")
            print(lang, variant, float(source @ vectors[-1]), processor.batch_decode(
                tokens, skip_special_tokens=True)[0].strip(), flush=True)
        print(lang, "pair", float(vectors[0] @ vectors[1]), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    compare(*map(Path, sys.argv[1:]))
