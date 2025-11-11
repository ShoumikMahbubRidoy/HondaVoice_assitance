import re

def normalize_text(s: str) -> str:
    # Lowercase, collapse whitespace
    t = s.lower().strip()
    t = re.sub(r"\s+", " ", t)
    # Common English fixes
    t = t.replace("night on", "light on").replace("night of", "light off").replace("night off", "light off")
    t = t.replace("lite on", "light on").replace("lite off", "light off")
    return t

def ja_en_normalize(s: str) -> str:
    """
    Light bilingual cleanup:
    - Normalize JA full-width punctuation
    - Map common katakana for 'light' and 'ambient'
    """
    t = s.replace("　", " ").replace("、", ",").replace("。", ".")
    # Common variants
    t = t.replace("ライトオン", "light on").replace("ライトオフ", "light off")
    t = t.replace("電気オン", "電気つけて").replace("電気オフ", "電気消して")
    return t
