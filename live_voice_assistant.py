<<<<<<< HEAD
# -*- coding: utf-8 -*-
"""
live_voice_assistant.py
Capture at device-native SR, but ALWAYS resample to 16 kHz before VAD, SpeakerID, and Whisper.
Includes debug meters and simple command parsing.

Usage:
  python live_voice_assistant.py --device 1 --model small --debug
  python live_voice_assistant.py --device 1 --model medium --vad_threshold 0.25 --rms_gate 0.002
"""
import argparse
import json
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import whisper
from scipy.signal import resample_poly
from speechbrain.inference import EncoderClassifier  # SB >= 1.0


# ---- GLOBALS ----
TARGET_SR = 16000           # single canonical SR for VAD/ASR/SpeakerID
VAD_WIN_SAMPLES = 512       # Silero expects 512 samples @ 16k
SPEECH_PAD_END = 0.6        # trailing silence to finalize a segment
SEGMENT_MIN = 0.6
SEGMENT_MAX = 8.0
SPEAKER_DB = Path("voice_db/speakers.json")
EMBED_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

COMMANDS = {
    # English
    "light on": {"action": "LIGHT_ON"},
    "turn on the light": {"action": "LIGHT_ON"},
    "lights on": {"action": "LIGHT_ON"},
    "light off": {"action": "LIGHT_OFF"},
    "turn off the light": {"action": "LIGHT_OFF"},
    "lights off": {"action": "LIGHT_OFF"},
    # Japanese
    "電気オン": {"action": "LIGHT_ON"},
    "電気つけて": {"action": "LIGHT_ON"},
    "ライトオン": {"action": "LIGHT_ON"},
    "電気オフ": {"action": "LIGHT_OFF"},
    "電気消して": {"action": "LIGHT_OFF"},
    "ライトオフ": {"action": "LIGHT_OFF"},
}


def normalize_text(t: str) -> str:
    return t.strip().lower()


def parse_command(text: str):
    t = normalize_text(text)
    if t in COMMANDS:
        return COMMANDS[t]
    # fuzzy rules
    if "light" in t and "on" in t:  return {"action": "LIGHT_ON"}
    if "light" in t and "off" in t: return {"action": "LIGHT_OFF"}
    if "電気" in text and ("オン" in text or "つけ" in text): return {"action": "LIGHT_ON"}
    if "電気" in text and ("オフ" in text or "消し" in text): return {"action": "LIGHT_OFF"}
    return None


def load_db():
    if SPEAKER_DB.exists():
        return json.loads(SPEAKER_DB.read_text(encoding="utf-8"))
    return {"speakers": []}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono float32 to exactly 16 kHz."""
    if sr == TARGET_SR:
        return wav.astype(np.float32, copy=False)
    g = gcd(sr, TARGET_SR)
    up = TARGET_SR // g
    down = sr // g
    return resample_poly(wav.astype(np.float32, copy=False), up, down).astype(np.float32, copy=False)


def resample_and_fit_512(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 16k and return EXACTLY 512 samples (pad/trim center)."""
    y = resample_to_16k(wav, sr)
    n = y.size
    if n == VAD_WIN_SAMPLES:
        return y
    out = np.zeros(VAD_WIN_SAMPLES, dtype=np.float32)
    if n < VAD_WIN_SAMPLES:
        out[:n] = y
        return out
    # trim center
    start = (n - VAD_WIN_SAMPLES) // 2
    return y[start:start + VAD_WIN_SAMPLES]


def identify_speaker(wav16k: np.ndarray, encoder: EncoderClassifier, threshold=0.68):
    db = load_db()
    if not db["speakers"]:
        return ("Unknown", 0.0)
    wav_t = torch.from_numpy(wav16k).float().unsqueeze(0)  # [1, T]
    with torch.no_grad():
        emb = encoder.encode_batch(wav_t).squeeze().cpu().numpy()
    best_name, best_score = "Unknown", -1.0
    for sp in db["speakers"]:
        ref = np.array(sp["embedding"], dtype=np.float32)
        a = emb / (np.linalg.norm(emb) + 1e-10)
        b = ref / (np.linalg.norm(ref) + 1e-10)
        score = float(np.dot(a, b))
        if score > best_score:
            best_score, best_name = score, sp["name"]
    if best_score < threshold:
        return ("Unknown", best_score)
    return (best_name, best_score)


def process_segment(wav_native: np.ndarray, sr_native: int, asr, encoder, threshold, debug=False):
    # Speaker ID on 16k
    wav16k = resample_to_16k(wav_native, sr_native)
    name, score = identify_speaker(wav16k, encoder, threshold=threshold)

    # Whisper can read any sr from file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, wav_native, sr_native)
        tmp_path = tmp.name

    result = asr.transcribe(tmp_path, task="transcribe", language=None)
    text = result.get("text", "").strip()
    cmd = parse_command(text)
    rms = float(np.sqrt(np.mean(wav_native**2)) + 1e-12)

    print(f"\n[SEGMENT] Speaker: {name}  (score={score:.3f})  RMS={rms:.4f}")
    print(f"[TEXT]    {text}")
    if cmd:
        print(f"[ACTION]  {cmd['action']}  (hook device control here)")
    else:
        print("[ACTION]  (no command matched)")

    try:
        Path(tmp_path).unlink(missing_ok=True)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=None, help="Input device index (e.g., 1)")
    ap.add_argument("--model", type=str, default="small", help="Whisper model: tiny/base/small/medium/large")
    ap.add_argument("--threshold", type=float, default=0.68, help="Speaker ID cosine threshold")
    ap.add_argument("--vad_threshold", type=float, default=0.35, help="Silero VAD probability threshold")
    ap.add_argument("--rms_gate", type=float, default=0.004, help="Backup RMS gate")
    ap.add_argument("--debug", action="store_true", help="Print live VAD prob / RMS")
    args = ap.parse_args()

    # Load models
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] Torch device: {dev}")
    encoder = EncoderClassifier.from_hparams(source=EMBED_MODEL, run_opts={"device": dev})
    asr = whisper.load_model(args.model, device=dev)

    # Silero VAD (unpack model, utils)
    vad_model, _utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        trust_repo=True
    )

    # Open device at NATIVE SR (safe), then resample every chunk to 16k internally
    dinfo = sd.query_devices(args.device if args.device is not None else sd.default.device[0])
    native_sr = int(dinfo.get('default_samplerate') or 44100)
    in_ch = 1  # use mono
    frame_len_native = max(1, int(round(VAD_WIN_SAMPLES * native_sr / TARGET_SR)))
    print(f"[i] Input device {args.device} native SR = {native_sr} Hz, frame_len_native = {frame_len_native} samples")

    print("\n[READY] Speak clearly: 'light on/off' or '電気つけて/電気消して'  (Ctrl+C to stop)\n")

    buffer_native = np.zeros(0, dtype=np.float32)
    last_speech_time = None
    capturing = False

    try:
        with sd.InputStream(samplerate=native_sr, channels=in_ch, dtype="float32", device=args.device) as stream:
            while True:
                frames, _ = stream.read(frame_len_native)
                chunk_native = frames.reshape(-1)

                # meters on native
                rms = float(np.sqrt(np.mean(chunk_native**2)) + 1e-12)

                # VAD needs EXACTLY 512 samples @ 16k
                chunk_16k_512 = resample_and_fit_512(chunk_native, native_sr)
                tensor_16k = torch.from_numpy(np.ascontiguousarray(chunk_16k_512, dtype=np.float32))

                with torch.no_grad():
                    speech_prob = vad_model(tensor_16k, TARGET_SR).item()

                is_speech = (speech_prob > args.vad_threshold) or (rms > args.rms_gate)

                if args.debug:
                    print(f"prob={speech_prob:0.2f}  rms={rms:0.4f}  speech={is_speech}", end="\r")

                if is_speech and not capturing:
                    capturing = True
                    buffer_native = np.copy(chunk_native)
                    last_speech_time = time.time()
                elif is_speech and capturing:
                    buffer_native = np.concatenate([buffer_native, chunk_native])
                    last_speech_time = time.time()
                elif not is_speech and capturing:
                    buffer_native = np.concatenate([buffer_native, chunk_native])
                    if (time.time() - last_speech_time) >= SPEECH_PAD_END:
                        capturing = False
                        dur = len(buffer_native) / native_sr
                        if dur >= SEGMENT_MIN:
                            if dur > SEGMENT_MAX:
                                max_samples = int(SEGMENT_MAX * native_sr)
                                seg_native = buffer_native[:max_samples]
                            else:
                                seg_native = buffer_native
                            process_segment(seg_native, native_sr, asr, encoder, args.threshold, debug=args.debug)
                        buffer_native = np.zeros(0, dtype=np.float32)
                else:
                    # idle
                    pass
    except KeyboardInterrupt:
        print("\n[BYE] Stopped.")


if __name__ == "__main__":
    main()
=======
# -*- coding: utf-8 -*-
"""
live_voice_assistant.py
Capture at device-native SR, but ALWAYS resample to 16 kHz before VAD, SpeakerID, and Whisper.
Includes debug meters and simple command parsing.

Usage:
  python live_voice_assistant.py --device 1 --model small --debug
  python live_voice_assistant.py --device 1 --model medium --vad_threshold 0.25 --rms_gate 0.002
"""
import argparse
import json
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import whisper
from scipy.signal import resample_poly
from speechbrain.inference import EncoderClassifier  # SB >= 1.0


# ---- GLOBALS ----
TARGET_SR = 16000           # single canonical SR for VAD/ASR/SpeakerID
VAD_WIN_SAMPLES = 512       # Silero expects 512 samples @ 16k
SPEECH_PAD_END = 0.6        # trailing silence to finalize a segment
SEGMENT_MIN = 0.6
SEGMENT_MAX = 8.0
SPEAKER_DB = Path("voice_db/speakers.json")
EMBED_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

COMMANDS = {
    # English
    "light on": {"action": "LIGHT_ON"},
    "turn on the light": {"action": "LIGHT_ON"},
    "lights on": {"action": "LIGHT_ON"},
    "light off": {"action": "LIGHT_OFF"},
    "turn off the light": {"action": "LIGHT_OFF"},
    "lights off": {"action": "LIGHT_OFF"},
    # Japanese
    "電気オン": {"action": "LIGHT_ON"},
    "電気つけて": {"action": "LIGHT_ON"},
    "ライトオン": {"action": "LIGHT_ON"},
    "電気オフ": {"action": "LIGHT_OFF"},
    "電気消して": {"action": "LIGHT_OFF"},
    "ライトオフ": {"action": "LIGHT_OFF"},
}


def normalize_text(t: str) -> str:
    return t.strip().lower()


def parse_command(text: str):
    t = normalize_text(text)
    if t in COMMANDS:
        return COMMANDS[t]
    # fuzzy rules
    if "light" in t and "on" in t:  return {"action": "LIGHT_ON"}
    if "light" in t and "off" in t: return {"action": "LIGHT_OFF"}
    if "電気" in text and ("オン" in text or "つけ" in text): return {"action": "LIGHT_ON"}
    if "電気" in text and ("オフ" in text or "消し" in text): return {"action": "LIGHT_OFF"}
    return None


def load_db():
    if SPEAKER_DB.exists():
        return json.loads(SPEAKER_DB.read_text(encoding="utf-8"))
    return {"speakers": []}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono float32 to exactly 16 kHz."""
    if sr == TARGET_SR:
        return wav.astype(np.float32, copy=False)
    g = gcd(sr, TARGET_SR)
    up = TARGET_SR // g
    down = sr // g
    return resample_poly(wav.astype(np.float32, copy=False), up, down).astype(np.float32, copy=False)


def resample_and_fit_512(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 16k and return EXACTLY 512 samples (pad/trim center)."""
    y = resample_to_16k(wav, sr)
    n = y.size
    if n == VAD_WIN_SAMPLES:
        return y
    out = np.zeros(VAD_WIN_SAMPLES, dtype=np.float32)
    if n < VAD_WIN_SAMPLES:
        out[:n] = y
        return out
    # trim center
    start = (n - VAD_WIN_SAMPLES) // 2
    return y[start:start + VAD_WIN_SAMPLES]


def identify_speaker(wav16k: np.ndarray, encoder: EncoderClassifier, threshold=0.68):
    db = load_db()
    if not db["speakers"]:
        return ("Unknown", 0.0)
    wav_t = torch.from_numpy(wav16k).float().unsqueeze(0)  # [1, T]
    with torch.no_grad():
        emb = encoder.encode_batch(wav_t).squeeze().cpu().numpy()
    best_name, best_score = "Unknown", -1.0
    for sp in db["speakers"]:
        ref = np.array(sp["embedding"], dtype=np.float32)
        a = emb / (np.linalg.norm(emb) + 1e-10)
        b = ref / (np.linalg.norm(ref) + 1e-10)
        score = float(np.dot(a, b))
        if score > best_score:
            best_score, best_name = score, sp["name"]
    if best_score < threshold:
        return ("Unknown", best_score)
    return (best_name, best_score)


def process_segment(wav_native: np.ndarray, sr_native: int, asr, encoder, threshold, debug=False):
    # Speaker ID on 16k
    wav16k = resample_to_16k(wav_native, sr_native)
    name, score = identify_speaker(wav16k, encoder, threshold=threshold)

    # Whisper can read any sr from file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, wav_native, sr_native)
        tmp_path = tmp.name

    result = asr.transcribe(tmp_path, task="transcribe", language=None)
    text = result.get("text", "").strip()
    cmd = parse_command(text)
    rms = float(np.sqrt(np.mean(wav_native**2)) + 1e-12)

    print(f"\n[SEGMENT] Speaker: {name}  (score={score:.3f})  RMS={rms:.4f}")
    print(f"[TEXT]    {text}")
    if cmd:
        print(f"[ACTION]  {cmd['action']}  (hook device control here)")
    else:
        print("[ACTION]  (no command matched)")

    try:
        Path(tmp_path).unlink(missing_ok=True)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=None, help="Input device index (e.g., 1)")
    ap.add_argument("--model", type=str, default="small", help="Whisper model: tiny/base/small/medium/large")
    ap.add_argument("--threshold", type=float, default=0.68, help="Speaker ID cosine threshold")
    ap.add_argument("--vad_threshold", type=float, default=0.35, help="Silero VAD probability threshold")
    ap.add_argument("--rms_gate", type=float, default=0.004, help="Backup RMS gate")
    ap.add_argument("--debug", action="store_true", help="Print live VAD prob / RMS")
    args = ap.parse_args()

    # Load models
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] Torch device: {dev}")
    encoder = EncoderClassifier.from_hparams(source=EMBED_MODEL, run_opts={"device": dev})
    asr = whisper.load_model(args.model, device=dev)

    # Silero VAD (unpack model, utils)
    vad_model, _utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        trust_repo=True
    )

    # Open device at NATIVE SR (safe), then resample every chunk to 16k internally
    dinfo = sd.query_devices(args.device if args.device is not None else sd.default.device[0])
    native_sr = int(dinfo.get('default_samplerate') or 44100)
    in_ch = 1  # use mono
    frame_len_native = max(1, int(round(VAD_WIN_SAMPLES * native_sr / TARGET_SR)))
    print(f"[i] Input device {args.device} native SR = {native_sr} Hz, frame_len_native = {frame_len_native} samples")

    print("\n[READY] Speak clearly: 'light on/off' or '電気つけて/電気消して'  (Ctrl+C to stop)\n")

    buffer_native = np.zeros(0, dtype=np.float32)
    last_speech_time = None
    capturing = False

    try:
        with sd.InputStream(samplerate=native_sr, channels=in_ch, dtype="float32", device=args.device) as stream:
            while True:
                frames, _ = stream.read(frame_len_native)
                chunk_native = frames.reshape(-1)

                # meters on native
                rms = float(np.sqrt(np.mean(chunk_native**2)) + 1e-12)

                # VAD needs EXACTLY 512 samples @ 16k
                chunk_16k_512 = resample_and_fit_512(chunk_native, native_sr)
                tensor_16k = torch.from_numpy(np.ascontiguousarray(chunk_16k_512, dtype=np.float32))

                with torch.no_grad():
                    speech_prob = vad_model(tensor_16k, TARGET_SR).item()

                is_speech = (speech_prob > args.vad_threshold) or (rms > args.rms_gate)

                if args.debug:
                    print(f"prob={speech_prob:0.2f}  rms={rms:0.4f}  speech={is_speech}", end="\r")

                if is_speech and not capturing:
                    capturing = True
                    buffer_native = np.copy(chunk_native)
                    last_speech_time = time.time()
                elif is_speech and capturing:
                    buffer_native = np.concatenate([buffer_native, chunk_native])
                    last_speech_time = time.time()
                elif not is_speech and capturing:
                    buffer_native = np.concatenate([buffer_native, chunk_native])
                    if (time.time() - last_speech_time) >= SPEECH_PAD_END:
                        capturing = False
                        dur = len(buffer_native) / native_sr
                        if dur >= SEGMENT_MIN:
                            if dur > SEGMENT_MAX:
                                max_samples = int(SEGMENT_MAX * native_sr)
                                seg_native = buffer_native[:max_samples]
                            else:
                                seg_native = buffer_native
                            process_segment(seg_native, native_sr, asr, encoder, args.threshold, debug=args.debug)
                        buffer_native = np.zeros(0, dtype=np.float32)
                else:
                    # idle
                    pass
    except KeyboardInterrupt:
        print("\n[BYE] Stopped.")


if __name__ == "__main__":
    main()
>>>>>>> f2c6f1bb899b484d38f58067c85a56cacc0434b6
