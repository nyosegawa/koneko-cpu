"""Collect the official networks' inputs and outputs for isolated comparisons."""
import argparse
from pathlib import Path

import librosa
import torch
import torchaudio
from kittenml.kittentts2.speaker import SpeakerEncoder, _load_waveform, load_speaker_head
from kittenml.kittentts2.vocoder import S3Codec, _load_decoder_reference
from kittenml.kittentts2.s3gen import extract_feature
from safetensors import safe_open


@torch.inference_mode()
def reference(model, wav, dest):
    dest.mkdir(exist_ok=True, parents=True)

    def save(key, x):
        print(key, tuple(x.shape), flush=True)
        x.float().contiguous().numpy().tofile(dest / (key + ".f32"))

    enc = SpeakerEncoder(model / "speaker/model.safetensors", device="cpu")
    save("wave", _load_waveform(wav, "cpu"))
    x = torch.from_numpy(enc(wav))[None]
    save("unit", x)
    with safe_open(model / "lm/model-ternary.safetensors", framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys() if k.startswith("spk_proj.")}
    head = load_speaker_head(2048, None, "cpu", torch.bfloat16, state=state)
    save("speaker", head(x.bfloat16()))
    codec = S3Codec(device="cpu", student_weights=model / "decoders/student_w4.pt")
    tokenizer = codec.s3gen.tokenizer
    full = torch.from_numpy(librosa.load(str(wav), sr=16000)[0])[None]
    clip = torch.from_numpy(_load_decoder_reference(str(wav))[:96000])[None]
    prompt = torchaudio.transforms.Resample(24000, 16000)(clip)
    save("full", full)
    save("clip", clip)
    save("prompt", prompt)
    save("bank", extract_feature(prompt)[0])
    for key, signal in [("full", full), ("prompt", prompt)]:
        mel = tokenizer.log_mel_spectrogram(signal).transpose(1, 2)
        save(key + "_mel", mel)

        def save_projection(module, inputs, out):
            if mel.shape[1] > 3000:
                blocks = out.reshape(-1, 750, 8)
                parts = []
                for i, block in enumerate(blocks):
                    length = min(750, (mel.shape[1] - 2600*i + 3) // 4)
                    end = length - 50 if i+1 < len(blocks) else length
                    parts.append(block[50 if i else 0:end])
                out = torch.cat(parts)
            save(key + "_proj", out)

        projection = tokenizer.quantizer._codebook.project_down
        hook = projection.register_forward_hook(save_projection)
        if key == "full":
            save("reference_tokens", torch.tensor(codec.encode_reference(wav)))
        else:
            out = codec.reference_conditioning(wav)
            for name in ("prompt_token", "prompt_feat", "embedding"):
                save(name, out[name])
        hook.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "wav", "dest"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(3)
    reference(**vars(p.parse_args()))
