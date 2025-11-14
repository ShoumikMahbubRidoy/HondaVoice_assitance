import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 48000
DURATION = 5
DEVICE = 15   # your Realtek microphone

def record():
    print("Recording 5 seconds... speak Japanese now...")
    sd.default.device = DEVICE
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

def main():
    print("Loading model...")
    model = WhisperModel("large-v3", device="cpu", compute_type="int8")
    print("Model loaded. Recording...")

    wav = record()

    print("Transcribing...")
    segments, info = model.transcribe(
        wav,
        language="ja",               # force Japanese
        beam_size=5,
        best_of=5,
        vad_filter=False             # no VAD for testing
    )

    print("\n=== TRANSCRIPTION RESULT ===")
    print(f"Detected language: {info.language}")
    print(f"Language probability: {info.language_probability:.4f}")

    final_text = ""

    for seg in segments:
        print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")
        final_text += seg.text + " "

    print("\nFINAL:", final_text.strip())
    print("=====================================")

if __name__ == "__main__":
    main()
