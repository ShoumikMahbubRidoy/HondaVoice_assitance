# streaming_live_voice_assistant.py
# Bilingual (JP/EN) streaming voice assistant with Faster-Whisper + intent classifier + optional speaker ID
# OPTIMIZED: 2-4x faster than original Whisper with int8 quantization
# Sends UDP actions for selected intents; suppresses noisy "result/..." UDP on false positives.

import argparse
import queue
import sys
import time
import json
import socket
import re
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
import sounddevice as sd
# CHANGED: Import faster_whisper instead of whisper
from faster_whisper import WhisperModel
import torch
from joblib import load
from rapidfuzz import process, fuzz

# ===== ASR tuning (JP-first, EN-fallback) =====
ASR_CFG = {
    "beam_size": 5,
    "best_of": 5,
    "no_speech_threshold": 0.6,
    "log_prob_threshold": -1.0,  # Note: different param name in faster-whisper
    "compression_ratio_threshold": 2.4,
    "condition_on_previous_text": False,
    "vad_filter": True,  # Built-in VAD for even better filtering
}

ASR_RETRY_TEMPS = (0.0, 0.2, 0.4)

INITIAL_PROMPT = (
    "メニューオン, メニューオフ, カーデモ, ジェスチャー, ボイス, 音声認識, バックエンド, "
    "ambient red blue green yellow, menu on, menu off, car demo, gesture mode"
)

LANG_LOCK_AFTER = 2

# UPDATED: More aggressive RMS threshold
MIN_RMS = 0.008

# === UDP config ===
UDP_IP = "192.168.0.10"
UDP_PORT = 9000

def udp_send(msg: str):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(msg.encode("utf-8"), (UDP_IP, UDP_PORT))
    except Exception as e:
        print(f"[udp err] {e}")

# === Import your Normalizer and add a pickle-compat shim ===
try:
    from text_normalizer import Normalizer
except Exception:
    Normalizer = None

try:
    import __main__
    if Normalizer is not None and not hasattr(__main__, "Normalizer"):
        setattr(__main__, "Normalizer", Normalizer)
    if not hasattr(__main__, "normalize_text"):
        def normalize_text(s: str) -> str:
            s = unicodedata.normalize("NFKC", s or "")
            s = s.lower()
            s = re.sub(r"[^\wぁ-んァ-ン一-龥ー]+", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s
        setattr(__main__, "normalize_text", normalize_text)
except Exception as e:
    print(f"[shim warn] Normalizer aliasing failed: {e}")

# === Intent artifacts ===
BASE = Path(r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition")
MODEL_PATH = BASE / "intent_model.joblib"
LABELS_PATH = BASE / "intent_labels.json"
FALLBACKS_PATH = BASE / "fallback_phrases.json"

ART = load(str(MODEL_PATH))
NORMALIZER = ART.get("normalizer", None)
VEC = ART["vectorizer"]
CLF = ART["classifier"]

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    INTENT_LABELS = json.load(f)
with open(FALLBACKS_PATH, "r", encoding="utf-8") as f:
    FALLBACKS = json.load(f)

# --- universal, resilient normalizer ---
_re_punct_space = re.compile(r"[，,。．．｡･・!！?？:：;；\"""''()\[\]{}<>＜＞…~〜ー\-_/\\|@#%^&*+=`]")
_re_space = re.compile(r"\s+")

def _basic_normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.lower()
    s = _re_punct_space.sub(" ", s)
    s = _re_space.sub(" ", s).strip()
    return s

def safe_normalize(s: str) -> str:
    if NORMALIZER is not None and hasattr(NORMALIZER, "normalize_one"):
        try:
            return NORMALIZER.normalize_one(s)
        except Exception:
            pass
    if NORMALIZER is not None and hasattr(NORMALIZER, "transform"):
        try:
            out = NORMALIZER.transform([s])
            if out and isinstance(out, (list, tuple)):
                return out[0]
        except Exception:
            pass
    try:
        import __main__
        if hasattr(__main__, "normalize_text"):
            return __main__.normalize_text(s)
    except Exception:
        pass
    return _basic_normalize(s)

# NEW: Repetition detection for hallucinations
def _is_repetitive(text: str, max_repeat_ratio: float = 0.5) -> bool:
    """Detect if text is mostly repeated tokens (hallucination signature)."""
    tokens = text.split()
    if len(tokens) < 3:
        return False
    
    counts = Counter(tokens)
    most_common_count = counts.most_common(1)[0][1]
    repeat_ratio = most_common_count / len(tokens)
    
    return repeat_ratio > max_repeat_ratio

def _predict_proba(texts):
    xt = [safe_normalize(t) for t in texts]
    xv = VEC.transform(xt)
    return CLF.predict_proba(xv)

def classify_intent(text: str, prob_threshold: float = 0.65):
    if not text:
        return None, 0.0
    proba = _predict_proba([text])[0]
    best_idx = int(np.argmax(proba))
    best_label = CLF.classes_[best_idx]
    best_prob = float(proba[best_idx])
    if best_prob >= prob_threshold:
        return best_label, best_prob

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

# === Optional Speaker ID ===
try:
    from speaker_id import SpeakerIdentifier
    HAVE_SPK = True
except Exception as e:
    print(f"[warn] SpeakerIdentifier not available: {e}")
    HAVE_SPK = False

def safe_init_speaker_id(enroll_dir: Path):
    if not HAVE_SPK:
        return None
    try:
        return SpeakerIdentifier(enroll_dir=enroll_dir)
    except TypeError:
        try:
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

# === Mic helpers ===
def pick_input_device(prefer_api="Windows WASAPI", name_hint=None):
    devs = sd.query_devices()
    apis = sd.query_hostapis()
    def api_name(idx): return apis[devs[idx]["hostapi"]]["name"]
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

# CHANGED: Updated for faster-whisper segment format
def _conf_from_segments(segments):
    """Extract confidence metrics from faster-whisper segments."""
    avg_logprob, max_ns = None, None
    segment_list = list(segments)  # faster-whisper returns generator
    
    if not segment_list:
        return None, None
    
    for seg in segment_list:
        # faster-whisper has avg_logprob directly on segment
        if hasattr(seg, 'avg_logprob'):
            lp = seg.avg_logprob
            avg_logprob = lp if avg_logprob is None else max(avg_logprob, lp)
        
        # faster-whisper has no_speech_prob directly on segment
        if hasattr(seg, 'no_speech_prob'):
            ns = seg.no_speech_prob
            max_ns = ns if max_ns is None else max(max_ns, ns)
    
    return avg_logprob, max_ns

def _latin_ratio(s: str) -> float:
    if not s:
        return 0.0
    keep = [c for c in s if not c.isspace()]
    if not keep:
        return 0.0
    latin = sum(
        1 for c in keep
        if ("a" <= c.lower() <= "z") or c.isdigit() or c in ".,!?'-:;/()[]{}\""
    )
    return latin / len(keep)

def _looks_english(s: str) -> bool:
    return _latin_ratio(s) > 0.6

# === Action router + UDP mapping ===
INTENT_TO_ACTION = {
    "MENU_ON": "action/menu_on",
    "MENU_OFF": "action/menu_off",
    "CAR_DEMO": "action/car_demo",
    "GESTURE": "action/gesture",
    "VOICE": "action/voice",
    "BACKEND": "action/backend",
}

COLOR_ALIASES = {
    "red":    {"red", "れっど", "赤"},
    "blue":   {"blue", "ぶるー", "青"},
    "green":  {"green", "ぐりーん", "緑"},
    "yellow": {"yellow", "いえろー", "黄", "黄色"},
}

def _color_from_text(text: str):
    t = safe_normalize(text)
    for color, keys in COLOR_ALIASES.items():
        for k in keys:
            if k in t:
                return color
    return None

def route_action(intent: str, text: str, *, send_udp_actions: bool = True, debug=False):
    def log(act): print(f"[ACTION] {act}  (hook device control here)")
    if intent is None:
        print("[ACTION] (no command matched)")
        return

    if intent in ("MENU_ON", "MENU_OFF", "CAR_DEMO", "GESTURE", "VOICE", "BACKEND"):
        msg = INTENT_TO_ACTION[intent]
        if send_udp_actions:
            udp_send(msg)
            if debug: print(f"[UDP→{UDP_IP}:{UDP_PORT}] {msg}")
        log(intent)
        return

    if intent == "AMBIENT_SET_COLOR":
        color = _color_from_text(text)
        if color in ("red", "blue", "green", "yellow"):
            msg = f"action/{color}"
            if send_udp_actions:
                udp_send(msg)
                if debug: print(f"[UDP→{UDP_IP}:{UDP_PORT}] {msg}")
        log(f"AMBIENT_SET_COLOR={color or 'unknown'}")
        return

    log(intent)

# === Audio callback ===
def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    audio_q.put(indata.copy())

# -------------------------------------------------------------
#  === FASTER-WHISPER transcribe with hard-locked JP/EN + strict gating ===
# -------------------------------------------------------------
def transcribe_buffer(model, pcm, sr, lang_state, debug=False):
    """
    OPTIMIZED: Uses faster-whisper for 2-4x speed improvement.
    """
    # --- Energy gate ---
    tensor = np.squeeze(pcm).astype(np.float32)
    rms = float(np.sqrt(np.mean(tensor**2))) if tensor.size > 0 else 0.0
    
    if rms < MIN_RMS:
        if debug:
            print(f"[GATE] Rejected: RMS={rms:.4f} < {MIN_RMS}")
        return "", "ja", {"avg_logprob": None, "max_no_speech_prob": 1.0, "bad": True, "reason": "low_rms"}, lang_state
    else:
        if debug:
            print(f"[GATE] Passed: RMS={rms:.4f}")

    # Prepare audio (faster-whisper expects numpy array directly)
    wav = tensor
    
    # Resample if needed
    if sr != 16000:
        import torchaudio
        wav_tensor = torch.from_numpy(np.expand_dims(wav, 0))
        wav_resampled = torchaudio.functional.resample(wav_tensor, sr, 16000)
        wav = wav_resampled.numpy()[0]

    def _decode(language: str, temperature: float = 0.0):
        """
        CHANGED: faster-whisper uses different API.
        Returns (segments_generator, info_dict)
        """
        segments, info = model.transcribe(
            wav,
            language=language,
            task="transcribe",
            initial_prompt=INITIAL_PROMPT,
            temperature=temperature,
            beam_size=ASR_CFG["beam_size"],
            best_of=ASR_CFG["best_of"],
            vad_filter=ASR_CFG["vad_filter"],
            vad_parameters=dict(
                threshold=ASR_CFG["no_speech_threshold"],
                min_silence_duration_ms=500,
            ),
            log_prob_threshold=ASR_CFG["log_prob_threshold"],
            compression_ratio_threshold=ASR_CFG["compression_ratio_threshold"],
            condition_on_previous_text=ASR_CFG["condition_on_previous_text"],
        )
        return segments, info

    # Pass 1 — Japanese first
    segments_ja, info_ja = _decode("ja", 0.0)
    segments_ja = list(segments_ja)  # Convert generator to list
    
    text = " ".join([seg.text for seg in segments_ja]).strip()
    avg_lp, max_ns = _conf_from_segments(segments_ja)

    # Base reliability checks
    norm_text = safe_normalize(text)
    low_conf = (
        (avg_lp is not None and avg_lp < -0.6) or
        (max_ns is not None and max_ns > 0.65) or
        len(norm_text) < 3
    )

    # If it looks English OR JP is low-confidence → try EN
    if _looks_english(text) or low_conf:
        segments_en, info_en = _decode("en", 0.0)
        segments_en = list(segments_en)
        
        text_en = " ".join([seg.text for seg in segments_en]).strip()
        avg_lp_en, max_ns_en = _conf_from_segments(segments_en)

        norm_en = safe_normalize(text_en)
        low_conf_en = (
            (avg_lp_en is not None and avg_lp_en < -0.6) or
            (max_ns_en is not None and max_ns_en > 0.65) or
            len(norm_en) < 3
        )

        score_ja = (avg_lp or -99.0) - (max_ns or 0.0)
        score_en = (avg_lp_en or -99.0) - (max_ns_en or 0.0)

        if not low_conf_en and score_en >= score_ja:
            text, avg_lp, max_ns, lang = text_en, avg_lp_en, max_ns_en, "en"
        else:
            lang = "ja"
    else:
        lang = "ja"

    # Final validation
    norm_text = safe_normalize(text)
    if (
        not norm_text or
        len(norm_text) < 3 or
        (avg_lp is not None and avg_lp < -0.7) or
        (max_ns is not None and max_ns > 0.75)
    ):
        meta = {
            "avg_logprob": avg_lp,
            "max_no_speech_prob": max_ns,
            "bad": True,
            "reason": "low_conf",
        }
        if debug:
            print(f"[GATE] Rejected: low_conf (avg_lp={avg_lp}, max_ns={max_ns})")
        return "", lang, meta, lang_state

    # Check for repetitive hallucination
    if _is_repetitive(text, max_repeat_ratio=0.5):
        meta = {
            "avg_logprob": avg_lp,
            "max_no_speech_prob": max_ns,
            "bad": True,
            "reason": "repetitive_hallucination",
        }
        if debug:
            print(f"[GATE] Rejected: repetitive pattern detected")
        return "", lang, meta, lang_state

    # Temperature retry (if needed)
    if avg_lp is not None and avg_lp < -1.2:
        for temp in ASR_RETRY_TEMPS:
            segments_retry, _ = _decode(lang, temp)
            segments_retry = list(segments_retry)
            txt_r = " ".join([seg.text for seg in segments_retry]).strip()
            norm_r = safe_normalize(txt_r)
            if len(norm_r) > len(norm_text):
                text, norm_text = txt_r, norm_r
            if len(norm_text) >= 3:
                break
        # Recalculate confidence after retry
        segments_final, _ = _decode(lang, 0.0)
        avg_lp, max_ns = _conf_from_segments(list(segments_final))

    # Update language lock state
    if text:
        last = lang_state.get("last")
        streak = lang_state.get("streak", 0)
        if last == lang:
            streak += 1
        else:
            streak = 1
        lang_state["last"] = lang
        lang_state["streak"] = streak
        if streak >= LANG_LOCK_AFTER:
            lang_state["locked"] = lang

    meta = {"avg_logprob": avg_lp, "max_no_speech_prob": max_ns, "bad": False}
    return text, lang, meta, lang_state

# === Raw text UDP suppression logic ===
COURTESY_SET = {
    "thank you", "thanks", "thanks a lot", "thank you so much", "ok", "okay", "yeah", "yes", "no",
    "ありがとう", "ありがとうございます", "ありがとうございました", "ご視聴ありがとうございました",
    "どうも", "はい", "いいえ", "りょうかい", "了解",
    "メンテナンス", "メンテナンス中",
    "チャンネル登録", "字幕",
    "subtitle", "subtitles",
    "thank you for watching",
    "gracias", "merci", "danke", "grazie", "спасибо", "شكرا", "谢谢", "고마워요", "감사합니다", "obrigado", "ขอบคุณ",
}

MIN_CHAR_LEN = 6
REPEAT_DEBOUNCE_SEC = 4.0

_last_sent_text = {"text": None, "t": 0.0}

def should_send_raw_udp(text: str, meta: dict, now: float, debug=False) -> bool:
    """Decide whether to send 'result/<text>' over UDP."""
    if not text:
        return False

    norm = safe_normalize(text)

    if len(norm) < MIN_CHAR_LEN:
        if debug: print("[udp gate] too short")
        return False

    stripped = norm.strip("。．.!！?？")
    if norm in COURTESY_SET or stripped in COURTESY_SET:
        if debug: print("[udp gate] courtesy/no-content phrase")
        return False

    if re.match(r'^[A-Za-z0-9,、\s]+$', text):
        tokens = text.replace(',', ' ').replace('、', ' ').split()
        if len(tokens) > 10 and len(set(tokens)) < 5:
            if debug: print("[udp gate] alphabet/number spam")
            return False

    if _is_repetitive(text, max_repeat_ratio=0.4):
        if debug: print("[udp gate] repetitive content")
        return False

    avg_lp = meta.get("avg_logprob")
    if avg_lp is not None and avg_lp < -1.0:
        if debug: print(f"[udp gate] low avg_logprob {avg_lp:.2f}")
        return False
    
    m_ns = meta.get("max_no_speech_prob")
    if m_ns is not None and m_ns > 0.8:
        if debug: print(f"[udp gate] high no_speech_prob {m_ns:.2f}")
        return False

    if _last_sent_text["text"] == norm and (now - _last_sent_text["t"]) < REPEAT_DEBOUNCE_SEC:
        if debug: print("[udp gate] debounce repeat")
        return False

    return True

def mark_sent(text: str, now: float):
    norm = safe_normalize(text)
    _last_sent_text["text"] = norm
    _last_sent_text["t"] = now

# === Main ===
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None, help="input device index")
    parser.add_argument("--model", type=str, default="base", help="whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-udp-raw", action="store_true", help="disable sending result/<text> UDP")
    parser.add_argument("--compute-type", type=str, default="int8", 
                        help="compute type: float16, int8, int8_float16 (int8 = fastest)")
    args = parser.parse_args()

    # Pick input device
    if args.device is not None:
        in_dev = int(args.device)
    else:
        in_dev = pick_input_device(prefer_api="Windows WASAPI", name_hint="Mic Array")
    sd.default.device = (in_dev, None)
    native_sr = int(sd.query_devices(in_dev)["default_samplerate"])
    print(f"[i] Using input device {in_dev}: {sd.query_devices(in_dev)['name']} @ {native_sr} Hz")

    # CHANGED: Load faster-whisper model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] Torch device: {device}")
    print(f"[i] Loading faster-whisper model '{args.model}' with compute_type='{args.compute_type}'...")
    
    model = WhisperModel(
        args.model,
        device=device,
        compute_type=args.compute_type,  # int8 for 2-3x speedup
        num_workers=4  # Parallel processing
    )
    print(f"[i] Model loaded successfully (faster-whisper optimized)")

    # Speaker ID (optional)
    enroll_dir = BASE / "enrollments"
    spk = safe_init_speaker_id(enroll_dir)

    # Stream
    global audio_q
    audio_q = queue.Queue()
    print("[READY] Speak freely in Japanese (preferred) or a little English (Ctrl+C to stop)\n")

    lang_state = {"locked": None, "last": None, "streak": 0}

    with sd.InputStream(
        device=in_dev,
        channels=1,
        samplerate=native_sr,
        dtype="float32",
        blocksize=0,
        callback=audio_callback,
    ):
        buf = []
        target_ms = 1200
        samples_per_chunk = int(native_sr * (target_ms / 1000.0))
        seen_lang = None

        try:
            while True:
                while not audio_q.empty() and sum(len(b) for b in buf) < samples_per_chunk:
                    buf.append(audio_q.get_nowait())
                if sum(len(b) for b in buf) < samples_per_chunk:
                    time.sleep(0.01)
                    continue

                chunk = np.concatenate(buf, axis=0)
                buf.clear()

                text, lang, meta, lang_state = transcribe_buffer(model, chunk, native_sr, lang_state, debug=args.debug)
                now = time.time()

                if not text and meta.get("bad", False):
                    if args.debug:
                        reason = meta.get("reason", "unknown")
                        print(f"[DEBUG] Rejected: {reason}")
                    if meta.get("reason") not in ("low_rms", "repetitive_hallucination"):
                        print("聞き取れませんでした。もう一度お願いします。 / I couldn't catch that, please say it again.")
                    continue

                if text:
                    if lang and lang != seen_lang:
                        label = "Ja" if lang == "ja" else "En"
                        print(f"Detected language: {label}")
                        seen_lang = lang

                    print(f"[USER SAID] {text}")

                    if spk and hasattr(spk, "identify_numpy"):
                        try:
                            who, score = spk.identify_numpy(chunk, native_sr)
                            label = who if who else "Unknown"
                            print(f"[SPEAKER] {label} ({score:.2f})")
                        except Exception as e:
                            if args.debug:
                                print(f"[SPEAKER ERR] {e}")

                    if not args.no_udp_raw and should_send_raw_udp(text, meta, now, debug=args.debug):
                        msg = f"result/{text}"
                        udp_send(msg)
                        if args.debug:
                            print(f"[UDP→{UDP_IP}:{UDP_PORT}] {msg}")
                        mark_sent(text, now)

                    intent, conf = classify_intent(text, prob_threshold=0.65)
                    if intent is None:
                        print("[ROUTER] (no command matched)")
                    else:
                        print(f"[ROUTER] intent={intent} conf={conf:.2f}")
                        route_action(intent, text, send_udp_actions=True, debug=args.debug)

                else:
                    if args.debug:
                        print("[dbg] (no text)")

        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt detected, shutting down.")
            return

if __name__ == "__main__":
    main()