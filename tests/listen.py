"""Generate parallel speech from one token history, then transcribe the pairs offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, "tools")
from generate import load_voice

LINES = {
    "en": ["That sounds like a really long day. Do you want to talk about it?",
           "I made some tea for you.", "Please close the window before you leave.",
           "She usually walks to work.", "Where did you put the keys?", "Let's meet at the station.",
           "The train is running late.", "My brother lives in London.", "The water is too cold.",
           "We can try again tomorrow."],
    "es": ["Parece que ha sido un día muy largo.", "Te preparé un poco de té.",
           "Cierra la ventana antes de salir.", "Ella suele ir al trabajo a pie.",
           "¿Dónde dejaste las llaves?", "Nos vemos en la estación.", "El tren viene con retraso.",
           "Mi hermano vive en Londres.", "El agua está demasiado fría.", "Mañana podemos intentarlo de nuevo."],
    "zh": ["今天过得怎么样？想和我聊聊吗？", "我给你泡了一杯茶。", "出门之前请关上窗户。", "她平时走路去上班。",
           "你把钥匙放在哪里了？", "我们在车站见面吧。", "火车晚点了。", "我哥哥住在伦敦。", "水太冷了。", "我们明天可以再试一次。"],
}


def generate(assets, dest):
    dest.mkdir(exist_ok=True, parents=True)
    folder = assets / "cpp/default"
    r = load_voice(folder / "voices.json", "Bella")
    from kittenml.kittentts2 import vocoder
    vocoder.CFM_TIMESTEPS = 1
    m = vocoder.S3Codec(device="cpu")
    voice = {k: torch.tensor(r[k]) for k in ("prompt_token", "prompt_feat", "embedding")}
    voice.update(prompt_token_len=torch.tensor([voice["prompt_token"].shape[1]]), prompt_feat_len=None)
    for lang, lines in LINES.items():
        for i, text in enumerate(lines):
            stem = dest / f"{lang}{i}"
            report = stem.with_suffix(".json")
            if not report.exists():
                subprocess.run([sys.executable, "tools/generate.py", "--assets", assets, "--cache", dest / "test.kv",
                                "--text", text, "--output", report, "--threads", "4"], check=True)
            ids = json.loads(report.read_text())["chunks"][0]["audio_tokens"]
            torch.manual_seed(1)
            with torch.inference_mode():
                x = torch.as_tensor(m.decode(voice, ids))
            with wave.open(str(stem) + "-ref.wav", "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", ""))
                f.writeframes((x * 32767).short().numpy().tobytes())
            print(stem, len(ids), flush=True)


def transcribe(dest):
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    name = "openai/whisper-base"
    processor = WhisperProcessor.from_pretrained(name, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(name, local_files_only=True).eval()
    for lang, lines in LINES.items():
        for i, text in enumerate(lines):
            values = []
            for suffix in ("ref", "ours"):
                with wave.open(str(dest / f"{lang}{i}-{suffix}.wav")) as f:
                    x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype("f") / 32768
                audio = torch.nn.functional.interpolate(torch.tensor(x)[None, None], size=len(x)*2//3,
                                                        mode="linear")[0, 0].numpy()
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                tokens = model.generate(inputs.input_features, attention_mask=inputs.attention_mask,
                                        language=lang, task="transcribe")
                values.append(processor.batch_decode(tokens, skip_special_tokens=True)[0].strip())
            print(lang, text, *values, sep="\t", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--assets", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.assets:
        generate(args.assets, args.dest)
    else:
        transcribe(args.dest)
