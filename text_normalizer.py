# text_normalizer.py
# Shared text pre-processing utility for both training and runtime.

import re
import unicodedata
from sklearn.base import BaseEstimator, TransformerMixin


class Normalizer(BaseEstimator, TransformerMixin):
    """Lower-case, normalize punctuation, and unify synonyms (EN/JP mixed)."""

    _ws_re = re.compile(r"\s+")
    _syn_map = [
        (re.compile(r"\b(head\s*light|headlight|head lamp|headlamp)s?\b", re.I), "headlight"),
        (re.compile(r"\b(cabin\s*light|reading\s*light|room\s*lamp|room\s*light)s?\b", re.I), "cabin light"),
        (re.compile(r"\bnavi(gate|gation)?\b", re.I), "navigate"),
        (re.compile(r"\b(ac|air\s*con(dition(er)?)?)\b", re.I), "ac"),
        (re.compile(r"\b(vol[. ]?up|increase volume|turn (the )?volume up)\b", re.I), "volume up"),
        (re.compile(r"\b(vol[. ]?down|decrease volume|turn (the )?volume down)\b", re.I), "volume down"),
        (re.compile(r"\b(next song|next track)\b", re.I), "next track"),
        (re.compile(r"\b(previous song|prev(ious)? track)\b", re.I), "previous track"),
        (re.compile(r"\b(window)s?\b", re.I), "window"),
        (re.compile(r"ライト(を)?(つけて|オン)", re.I), "ライト つけて"),
        (re.compile(r"ライト(を)?(消して|オフ)", re.I), "ライト 消して"),
        (re.compile(r"(エアコン|AC)(を)?(つけて|オン)", re.I), "エアコン つけて"),
        (re.compile(r"(エアコン|AC)(を)?(消して|オフ)", re.I), "エアコン 消して"),
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for t in X:
            s = "" if t is None else str(t)
            s = unicodedata.normalize("NFKC", s)
            s = s.lower().strip()
            s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            s = re.sub(r"[_\-]+", " ", s)
            for pat, rep in self._syn_map:
                s = pat.sub(rep, s)
            s = self._ws_re.sub(" ", s).strip()
            out.append(s)
        return out
