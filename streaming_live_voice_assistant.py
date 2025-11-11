# streaming_live_voice_assistant.py
# Bilingual streaming voice assistant with Whisper + intent classifier + optional speaker ID
# Works on Windows WASAPI mics without writing sd.default.hostapi.

import argparse
import queue
import sys
import time
import json
import socket
from pathlib import Path

import numpy as np
import sounddevice as sd
import whisper
import torch

# ---------- Intent runtime (shared artifacts) ----------
from joblib import load
from rapidfuzz import process, fuzz

# IMPORTANT: import the Normalizer you trained with
from text_normalizer import Normalizer

# ---- Paths (adjust if you changed them) ----
BASE = Path(r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition")
MODEL_PATH = BASE / "intent_model.joblib"
LABELS_PATH = BASE / "intent_labels.json"
FALLBACKS_PATH = BASE / "fallback_phrases.json"

# Load trained artifacts (normalizer + vectorizer + classifier)
ART = load(str(MODEL_PATH))
NORMALIZER = ART.get("normalizer", None)   # text_normalizer.Normalizer instance
VEC = ART["vectorizer"]
CLF = ART["classifier"]

# ---- Robustness: guard against partially-pickled Normalizer ----
def _ensure_normalizer_ready(n):
    """
    Some pickled objects may miss compiled regex fields after code changes.
    This rebuilds a fresh Normalizer if critical attributes are missing.
    """
    if n is None:
        return Normalizer()
    # attributes used by transform()/normalize_one(); adjust to your class
    needed = ["_re_punct", "_re_space", "_table"]
    for k in needed:
        if not hasattr(n, k):
            # Fallback to a fresh, default Normalizer with the same behavior as training
            return Normalizer()
    return n

NORMALIZER = _ensure_normalizer_ready(NORMALIZER)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    INTENT_LABELS = json.load(f)
with open(FALLBACKS_PATH, "r", encoding="utf-8") as f:
    FALLBACKS = json.load(f)

def _predict_proba(texts):
    xt = NORMALIZER.transform(texts)
    xv = VEC.transform(xt)
    # CalibratedClassifierCV guarantees predict_proba
    return CLF.predict_proba(xv)

def classify_intent(text: str, prob_threshold: float = 0.65):
    if not text:
        return None, 0.0
    import numpy as _np
    proba = _predict_proba([text])[0]
    best_idx = int(_np.argmax(proba))
    best_label = CLF.classes_[best_idx]
    best_prob = float(proba[best_idx])

    if best_prob >= prob_threshold:
        return best_label, best_prob

    # fuzzy fallback if below threshold
    best_intent, best_score = None, -1
    for intent, examples in FALLBACKS.items():
        match = process.extractOne(text, examples, scorer=fuzz.WRatio, score_cutoff=78)
        if match:
            score = match[1]
            if score > best_score:
                best_score = score
                best_intent = intent
    if best_intent is not None:
        return best_intent, best_prob
    return None, best_prob

# ---------- Optional Speaker ID ----------
try:
    from speaker_id import SpeakerIdentifier
    HAVE_SPK = True
except Exception as e:
    print(f"[warn] SpeakerIdentifier not available: {e}")
    HAVE_SPK = False

def safe_init_speaker_id(enroll_dir: Path):
    """Try to construct SpeakerIdentifier without assuming a specific signature."""
    if not HAVE_SPK:
        return None
    try:
        # Try signature with enroll_dir
        return SpeakerIdentifier(enroll_dir=enroll_dir)
    except TypeError:
        try:
            # Try no-argument constructor then set enroll path if supported
            sid = SpeakerIdentifier()
            if hasattr(sid, "load_enrollments"):
                sid.load_enrollments(str(enroll_dir))
            return sid
        except Exception as e:
            print(f"[warn] SpeakerIdentifier init failed: {e}")
            return None
    except Exception as e:
        print(f"[warn] SpeakerIdentifier init failed: {e}")
        return None

# ---------- UDP Out ----------
UDP_IP = "192.168.0.10"
UDP_PORT = 9000
_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_udp_sock.setblocking(False)

def send_udp(msg: str, debug=False):
    try:
        _udp_sock.sendto(msg.encode("utf-8"), (UDP_IP, UDP_PORT))
        if debug:
            print(f"[UDP→{UDP_IP}:{UDP_PORT}] {msg}")
    except Exception as e:
        print(f"[UDP ERROR] {e}")

# Intents that map directly to action/<name>
INTENT_TO_ACTION = {
    "MENU_ON":  "action/menu_on",
    "MENU_OFF": "action/menu_off",
    "CAR_DEMO": "action/car_demo",
    "GESTURE":  "action/gesture",
    "VOICE":    "action/voice",
    "BACKEND":  "action/backend",
}

# Color extractor for AMBIENT_SET_COLOR (EN/JA → red/blue/green/yellow only)
def _color_from_text(text: str) -> str | None:
    t = text.lower()
    # English
    if "red" in t:    return "red"
    if "blue" in t:   return "blue"
    if "green" in t:  return "green"
    if "yellow" in t: return "yellow"
    # Japanese (kanji/kana)
    if ("赤" in t) or ("あか" in t):                 return "red"
    if ("青" in t) or ("あお" in t):                 return "blue"
    if ("緑" in t) or ("みどり" in t):               return "green"
    if ("黄" in t) or ("きいろ" in t) or ("黄色" in t): return "yellow"
    return None

# ---------- Sounddevice helpers ----------
def pick_input_device(prefer_api="Windows WASAPI", name_hint=None):
    """
    Return a good input device index.
    Prefer devices on the given host API (WASAPI on Windows is best).
    If name_hint is provided, prefer devices containing that text.
    """
    devs = sd.query_devices()
    apis = sd.query_hostapis()

    def api_name(idx):
        return apis[devs[idx]["hostapi"]]["name"]

    candidates = [i for i, d in enumerate(devs) if d.get("max_input_channels", 0) > 0]
    primary = [i for i in candidates if prefer_api in api_name(i)]

    def prefer_name(lst):
        if not name_hint:
            return lst
        nh = name_hint.lower()
        named = [i for i in lst if nh in devs[i]["name"].lower()]
        return named if named else lst

    preferred = prefer_name(primary) or prefer_name(candidates)
    if not preferred:
        raise RuntimeError("No input devices found.")
    return preferred[0]

# ---------- Router / actions (local hooks; UDP sending is done in main loop) ----------
def route_action(intent: str, text: str):
    """
    Map classified intents to your device control hooks (if needed locally).
    UDP sending is handled in the main loop to keep behavior explicit.
    """
    def log(act):
        print(f"[ACTION] {act}  (hook device control here)")
    if intent is None:
        print("[ACTION] (no command matched)")
        return

    # Some examples preserved for local debugging:
    if intent == "LIGHT_ON":
        log("LIGHT_ON")
    elif intent == "LIGHT_OFF":
        log("LIGHT_OFF")
    elif intent == "AMBIENT_SET_COLOR":
        color = _color_from_text(text) or "unknown"
        log(f"AMBIENT_SET_COLOR={color}")
    elif intent in ("AMBIENT_WARMER", "AMBIENT_COOLER",
                    "VOLUME_UP", "VOLUME_DOWN", "MUTE",
                    "TRACK_NEXT", "TRACK_PREV", "PLAY", "PAUSE",
                    "AC_ON", "AC_OFF", "TEMP_UP", "TEMP_DOWN",
                    "DEFOG_FRONT", "SEAT_HEATER_ON", "SEAT_HEATER_OFF",
                    "SEAT_LEVEL_UP", "SEAT_LEVEL_DOWN",
                    "WINDOW_OPEN", "WINDOW_CLOSE",
                    "DOOR_LOCK", "DOOR_UNLOCK",
                    "NAV_HOME", "NAV_WORK", "NAV_POI", "NAV_CANCEL",
                    "HOTWORD", "GREETING"):
        log(intent)
    else:
        print(f"[ACTION] (unhandled intent) {intent}")

# ---------- Audio + Whisper ----------
def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    audio_q.put(indata.copy())

def transcribe_buffer(model, pcm, sr):
    """
    Feed a short PCM chunk to Whisper for near-real-time text.
    """
    # Whisper expects mono float32 16000; resample if needed
    if sr != 16000:
        import torchaudio
        tensor = np.squeeze(pcm).astype(np.float32)
        wav = np.expand_dims(tensor, 0)
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), sr, 16000
        ).numpy()[0]
        audio = wav
        use_sr = 16000
    else:
        audio = np.squeeze(pcm).astype(np.float32)
        use_sr = sr

    result = model.transcribe(
        audio, language=None, fp16=True if model.device.type == "cuda" else False
    )
    text = (result.get("text") or "").strip()
    lang = result.get("language", None)
    return text, lang

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None, help="input device index")
    parser.add_argument("--model", type=str, default="base", help="whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    DEBUG = bool(args.debug)

    # Pick input
    if args.device is not None:
        in_dev = int(args.device)
    else:
        in_dev = pick_input_device(prefer_api="Windows WASAPI", name_hint="Mic Array")
    sd.default.device = (in_dev, None)
    native_sr = int(sd.query_devices(in_dev)["default_samplerate"])
    print(f"[i] Using input device {in_dev}: {sd.query_devices(in_dev)['name']} @ {native_sr} Hz")

    # Whisper model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] Torch / ASR device: {device}")
    model = whisper.load_model(args.model, device=device)

    # Speaker ID (optional)
    enroll_dir = BASE / "enrollments"
    spk = safe_init_speaker_id(enroll_dir)

    # Stream
    global audio_q
    audio_q = queue.Queue()

    print("[READY] Speak freely in English, Japanese, or mixed (Ctrl+C to stop)\n")

    with sd.InputStream(
        device=in_dev,
        channels=1,
        samplerate=native_sr,
        dtype="float32",
        blocksize=0,
        callback=audio_callback,
    ):
        buf = []
        target_ms = 1200  # ~1.2s chunks; adjust for latency vs accuracy
        samples_per_chunk = int(native_sr * (target_ms / 1000.0))
        seen_lang = None

        try:
            while True:
                # Build a chunk of ~target_ms
                while not audio_q.empty() and sum(len(b) for b in buf) < samples_per_chunk:
                    buf.append(audio_q.get_nowait())
                if sum(len(b) for b in buf) < samples_per_chunk:
                    time.sleep(0.01)
                    continue

                chunk = np.concatenate(buf, axis=0)
                buf.clear()

                # ASR
                text, lang = transcribe_buffer(model, chunk, native_sr)
                if not text:
                    if DEBUG:
                        print("[dbg] (no text)")
                    continue

                if lang and lang != seen_lang:
                    print(f"Detected language: {lang.capitalize()}")
                    seen_lang = lang

                print(f"[USER SAID] {text}")

                # Always send raw transcript
                send_udp(f"result/{text}", debug=DEBUG)

                # Speaker (optional)
                if spk and hasattr(spk, "identify_numpy"):
                    try:
                        who, score = spk.identify_numpy(chunk, native_sr)
                        label = who if who else "Unknown"
                        print(f"[SPEAKER] {label} ({score:.2f})")
                    except Exception as e:
                        if DEBUG:
                            print(f"[SPEAKER ERR] {e}")

                # Intent → allowed actions only
                intent, conf = classify_intent(text, prob_threshold=0.65)
                if intent is None:
                    print("[ROUTER] (no command matched)")
                else:
                    print(f"[ROUTER] intent={intent} conf={conf:.2f}")

                    # 1) Directly mapped actions
                    if intent in INTENT_TO_ACTION:
                        send_udp(INTENT_TO_ACTION[intent], debug=DEBUG)

                    # 2) Ambient color mapping (only red/blue/green/yellow)
                    elif intent == "AMBIENT_SET_COLOR":
                        color = _color_from_text(text)
                        if color in {"red", "blue", "green", "yellow"}:
                            send_udp(f"action/{color}", debug=DEBUG)

                    # Local hooks/logging (optional)
                    route_action(intent, text)

        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt detected, shutting down.")
            return

if __name__ == "__main__":
    main()
