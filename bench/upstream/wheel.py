"""Time the official wheel (kitten_tts_cpp), decoder included. KITTEN_MODEL may name a local copy of the model."""
import json
import os
import statistics

from kitten_tts_cpp import KittenTTS

LINES = {
    "en": "That sounds like a really long day. Do you want to talk about it?",
    "es": "Parece que ha sido un día muy largo. ¿Quieres contarme qué pasó?",
}


def measure(threads):
    model = KittenTTS(os.environ.get("KITTEN_MODEL", "KittenML/kitten-tts-2"), decoder="student_w4", threads=threads)
    model.generate_to_file("Hello there.", "warm.wav", voice="Bella")
    for lang, text in LINES.items():
        reports = []
        for _ in range(2):
            model.generate_to_file(text, f"wheel-{lang}-{threads}.wav", voice="Bella")
            reports.append(model.last_report)
        audio, lm, decoder = (statistics.mean(r[k] for r in reports)
                              for k in ("audio_seconds", "lm_seconds", "decoder_seconds"))
        yield dict(threads=threads, lang=lang, audio=audio, lm=lm, decoder=decoder, realtime=audio / (lm + decoder))


for threads in (2, 4):
    try:
        for row in measure(threads):
            print(json.dumps(row))
    except Exception as error:  # 2 threads failed on Muse; go on to 4
        print(json.dumps(dict(threads=threads, error=str(error)[:200])))
