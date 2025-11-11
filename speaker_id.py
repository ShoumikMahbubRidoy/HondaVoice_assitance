# speaker_id.py
import os
import json
import math
import numpy as np
import torch
import torchaudio
from typing import Tuple, Optional
from speechbrain.inference import EncoderClassifier  # speechbrain>=1.0 alias

VOICE_DB_DIR = os.path.join(os.path.dirname(__file__), "voice_db")
VOICE_DB_JSON = os.path.join(VOICE_DB_DIR, "speakers.json")
os.makedirs(VOICE_DB_DIR, exist_ok=True)

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for 1-D vectors."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return float(np.dot(a, b) / (na * nb))

def _ensure_16k_mono(wav: np.ndarray, sr: int) -> torch.Tensor:
    """
    wav: float32 numpy [-1,1], shape (T,) or (T, C)
    returns torch.float32 tensor [1, T16k] mono @ 16k
    """
    if wav.ndim == 2:  # (T, C) -> mono
        wav = np.mean(wav, axis=1)
    wav_t = torch.from_numpy(wav.astype(np.float32))  # [T]
    wav_t = wav_t.unsqueeze(0)  # [1, T]
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        wav_t = resampler(wav_t)
    return wav_t  # [1, T16k]

class SpeakerIdentifier:
    """
    Simple ECAPA-based speaker enrollment + identification.
    - Enroll: average embeddings over multiple recordings per speaker.
    - Identify: cosine similarity vs. enrolled means; returns (best_name, score).
    """

    def __init__(self, threshold: float = 0.65):
        # load once
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            savedir=os.path.join(VOICE_DB_DIR, "ecapa"),
        )
        self.threshold = float(threshold)
        self.db = self._load_db()

    # ---------- persistence ----------
    def _load_db(self):
        if os.path.exists(VOICE_DB_JSON):
            with open(VOICE_DB_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            # ensure numpy arrays
            for k in list(data.keys()):
                data[k] = np.asarray(data[k], dtype=np.float32).reshape(-1)
            return data
        return {}

    def _save_db(self):
        serializable = {k: v.tolist() for k, v in self.db.items()}
        with open(VOICE_DB_JSON, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)

    # ---------- embedding ----------
    @torch.inference_mode()
    def _embed(self, wav_16k_mono: torch.Tensor) -> np.ndarray:
        """
        wav_16k_mono: [1, T] float32
        returns 1-D numpy embedding (192,)
        """
        emb = self.classifier.encode_batch(wav_16k_mono)  # [1, 192]
        emb = emb.squeeze(0)  # [192]
        return emb.cpu().numpy().astype(np.float32)

    # ---------- public API ----------
    def enroll(self, name: str, wav: np.ndarray, sr: int) -> float:
        """
        Enroll/refresh a speaker template. Returns the template norm (debug).
        """
        name = str(name).strip()
        if not name:
            raise ValueError("Empty speaker name.")
        wav_t = _ensure_16k_mono(wav, sr)  # [1, T16k]
        emb = self._embed(wav_t)           # (192,)

        if name in self.db:
            prev = self.db[name].reshape(-1)
            new = (prev + emb) / 2.0
            self.db[name] = new.astype(np.float32)
        else:
            self.db[name] = emb

        self._save_db()
        return float(np.linalg.norm(self.db[name]))

    def identify(self, wav: np.ndarray, sr: Optional[int] = 16000) -> Tuple[str, float]:
        """
        Return (best_name, score). If score<threshold, returns ('Unknown', score).
        """
        if len(self.db) == 0:
            return ("Unknown", 0.0)

        wav_t = _ensure_16k_mono(wav, int(sr))  # [1, T16k]
        probe = self._embed(wav_t)              # (192,)

        best_name = "Unknown"
        best_score = -1.0
        for name, tmpl in self.db.items():
            score = _cosine(probe, tmpl)
            if score > best_score:
                best_name, best_score = name, score

        if best_score < self.threshold:
            return ("Unknown", float(best_score))
        return (best_name, float(best_score))
