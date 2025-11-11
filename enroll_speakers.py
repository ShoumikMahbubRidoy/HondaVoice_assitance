# enroll_speakers.py
import argparse
import numpy as np
import sounddevice as sd
import time
from speaker_id import SpeakerIdentifier  # ✅ fixed import

def record_audio(seconds: float, device: int = None, samplerate: int = 44100) -> np.ndarray:
    print(f"[i] Recording {seconds:.1f}s at {samplerate} Hz from device {device}")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="float32", device=device)
    sd.wait()
    return audio[:, 0]  # mono

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Speaker name to enroll")
    parser.add_argument("--device", type=int, help="Input device index (from `python -m sounddevice`)")
    parser.add_argument("--duration", type=float, default=6.0, help="Recording duration in seconds")
    args = parser.parse_args()

    # Initialize SpeakerIdentifier
    sid = SpeakerIdentifier()

    # Get default sample rate for selected device
    if args.device is not None:
        sr = int(sd.query_devices(args.device)["default_samplerate"])
    else:
        args.device = None
        sr = 44100

    # Countdown
    print(f"[READY] Speak naturally after the beep — recording starts in 2 seconds...")
    time.sleep(2)
    print("🎙️ Recording...")
    wav = record_audio(args.duration, device=args.device, samplerate=sr)
    print("[DONE] Recording complete.")

    # Enroll
    norm = sid.enroll(args.name, wav, sr)
    print(f"[OK] Enrolled '{args.name}'. Vector norm={norm:.3f}. You can re-run to refine.")

if __name__ == "__main__":
    main()
