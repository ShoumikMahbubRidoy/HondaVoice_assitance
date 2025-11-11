import os
import json
from openai import OpenAI

# Uses GPT-OSS via OpenAI-compatible API
client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"),
    api_key=os.getenv("OPENAI_API_KEY", "gpt-oss-local"),
)

SYSTEM = """You are an in-car voice intent router.
Return STRICT JSON with keys:
- intent (UPPER_SNAKE_CASE from allowed set)
- slots (object)
- lang ("en" or "ja")
- confidence (0..1 float)

If unclear, use intent=UNSURE with confidence<=0.5.
Allowed intents:
LIGHT_ON, LIGHT_OFF,
AMBIENT_SET_COLOR, AMBIENT_WARMER, AMBIENT_COOLER,
VOLUME_UP, VOLUME_DOWN, MUTE, TRACK_NEXT, TRACK_PREV, PLAY, PAUSE,
AC_ON, AC_OFF, TEMP_UP, TEMP_DOWN, TEMP_SET, DEFOG_FRONT,
SEAT_HEATER_ON, SEAT_HEATER_OFF, SEAT_LEVEL_UP, SEAT_LEVEL_DOWN,
WINDOW_OPEN, WINDOW_CLOSE, DOOR_LOCK, DOOR_UNLOCK,
NAV_HOME, NAV_WORK, NAV_POI, NAV_CANCEL, HOTWORD, GREETING, UNSURE.

If user says a color, set slots.color.
If user sets degrees, set slots.degrees_c as integer (Celsius).
Japanese phrases are valid. Identify lang accordingly.
"""

FEWSHOTS = [
    ("light on", {"intent":"LIGHT_ON","slots":{},"lang":"en","confidence":0.95}),
    ("light off", {"intent":"LIGHT_OFF","slots":{},"lang":"en","confidence":0.95}),
    ("ambient light red", {"intent":"AMBIENT_SET_COLOR","slots":{"color":"red"},"lang":"en","confidence":0.92}),
    ("set temperature to 22", {"intent":"TEMP_SET","slots":{"degrees_c":22},"lang":"en","confidence":0.92}),
    ("volume down", {"intent":"VOLUME_DOWN","slots":{},"lang":"en","confidence":0.92}),
    ("next track", {"intent":"TRACK_NEXT","slots":{},"lang":"en","confidence":0.90}),
    ("pause", {"intent":"PAUSE","slots":{},"lang":"en","confidence":0.90}),
    ("AC on", {"intent":"AC_ON","slots":{},"lang":"en","confidence":0.92}),
    ("defog front", {"intent":"DEFOG_FRONT","slots":{},"lang":"en","confidence":0.90}),
    ("電気つけて", {"intent":"LIGHT_ON","slots":{},"lang":"ja","confidence":0.95}),
    ("電気消して", {"intent":"LIGHT_OFF","slots":{},"lang":"ja","confidence":0.95}),
    ("アンビエントを青にして", {"intent":"AMBIENT_SET_COLOR","slots":{"color":"blue"},"lang":"ja","confidence":0.92}),
    ("22度にして", {"intent":"TEMP_SET","slots":{"degrees_c":22},"lang":"ja","confidence":0.92}),
    ("音量上げて", {"intent":"VOLUME_UP","slots":{},"lang":"ja","confidence":0.92}),
    ("ドアロック", {"intent":"DOOR_LOCK","slots":{},"lang":"ja","confidence":0.93}),
    ("最寄りのガソリンスタンド", {"intent":"NAV_POI","slots":{"poi":"ガソリンスタンド"},"lang":"ja","confidence":0.90}),
    ("こんにちは", {"intent":"GREETING","slots":{},"lang":"ja","confidence":0.85}),
]

def classify(text: str) -> dict:
    shots = "\n".join([f'User: {u}\nAssistant: {json.dumps(o, ensure_ascii=False)}' for u,o in FEWSHOTS])
    prompt = f"""{shots}
User: {text}
Assistant:"""
    resp = client.chat.completions.create(
        model=os.getenv("GPT_OSS_MODEL", "gpt-oss-mini"),
        temperature=0.0,
        max_tokens=200,
        messages=[
            {"role":"system","content":SYSTEM},
            {"role":"user","content":prompt}
        ],
        response_format={"type":"json_object"},
    )
    out = resp.choices[0].message.content
    data = json.loads(out)
    # Hardening
    if "intent" not in data: data["intent"] = "UNSURE"
    if "slots" not in data: data["slots"] = {}
    if "lang" not in data: data["lang"] = "en"
    if "confidence" not in data:
        data["confidence"] = 0.5 if data["intent"] == "UNSURE" else 0.7
    # Coerce numeric degree if present
    if "degrees_c" in data.get("slots", {}):
        try:
            data["slots"]["degrees_c"] = int(data["slots"]["degrees_c"])
        except Exception:
            data["intent"] = "UNSURE"
            data["confidence"] = 0.4
    return data
