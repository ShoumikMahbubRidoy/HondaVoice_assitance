# intent_classifier.py
# Train a high-accuracy intent classifier (Calibrated LinearSVC).
# Saves: intent_model.joblib, intent_labels.json, fallback_phrases.json

from __future__ import annotations
from text_normalizer import Normalizer
import os, json, re, random, warnings
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
from joblib import dump

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --------- Paths (keep these the same as your runtime) ----------
DATASET_PATH = r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition\voice_commands_dataset.csv"
MODEL_PATH   = r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition\intent_model.joblib"
LABELS_PATH  = r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition\intent_labels.json"
FALLBACKS_PATH = r"C:\Users\s-ridoy_d1\Desktop\Voice_Recognition\fallback_phrases.json"

# --------- Training knobs you can tweak ----------
TARGET_PER_CLASS = 24     # upsample every class to at least this many rows
RANDOM_SEED = 42
DEV_SPLIT = 0.20          # 20% holdout for accuracy report
N_JOBS = -1               # use all cores for grid-search

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --------- Text Normalizer (picklable, no lambdas) ----------
class Normalizer(BaseEstimator, TransformerMixin):
    """
    Lightweight normalizer:
    - Lowercase
    - Normalize punctuation / spaces
    - Map common synonyms to reduce variance (EN/JP mixed)
    """
    _ws_re = re.compile(r"\s+")
    # add light synonyms that help the model generalize
    _syn_map = [
        (re.compile(r"\b(head\s*light|headlight|head lamp|headlamp)s?\b", flags=re.I), "headlight"),
        (re.compile(r"\b(cabin\s*light|reading\s*light|room\s*lamp|room\s*light)s?\b", flags=re.I), "cabin light"),
        (re.compile(r"\bnavi(gate|gation)?\b", flags=re.I), "navigate"),
        (re.compile(r"\b(ac|air\s*con(dition(er)?)?)\b", flags=re.I), "ac"),
        (re.compile(r"\b(vol[. ]?up|increase volume|turn (the )?volume up)\b", flags=re.I), "volume up"),
        (re.compile(r"\b(vol[. ]?down|decrease volume|turn (the )?volume down)\b", flags=re.I), "volume down"),
        (re.compile(r"\b(next song|next track)\b", flags=re.I), "next track"),
        (re.compile(r"\b(previous song|prev(ious)? track)\b", flags=re.I), "previous track"),
        (re.compile(r"\b(window)s?\b", flags=re.I), "window"),
        # Japanese light normalizations (simple):
        (re.compile(r"ライト(を)?(つけて|オン)", flags=re.I), "ライト つけて"),
        (re.compile(r"ライト(を)?(消して|オフ)", flags=re.I), "ライト 消して"),
        (re.compile(r"(エアコン|AC)(を)?(つけて|オン)", flags=re.I), "エアコン つけて"),
        (re.compile(r"(エアコン|AC)(を)?(消して|オフ)", flags=re.I), "エアコン 消して"),
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for t in X:
            if t is None:
                t = ""
            # lowercase (keep basic JP chars as-is)
            s = str(t).strip().lower()
            # normalize punctuation to spaces
            s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            s = re.sub(r"[_\-]+", " ", s)
            # synonym mapping
            for pat, rep in self._syn_map:
                s = pat.sub(rep, s)
            # collapse spaces
            s = self._ws_re.sub(" ", s).strip()
            out.append(s)
        return out

# --------- Utilities ----------
def read_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    # expect 'phrase' and 'intent' columns
    cols = [c.lower().strip() for c in df.columns]
    rename_map = {}
    if "phrase" not in cols:
        # try to find likely column names
        for i, c in enumerate(cols):
            if c in ("text", "utterance", "sentence", "command"):
                rename_map[df.columns[i]] = "phrase"
    if "intent" not in cols:
        for i, c in enumerate(cols):
            if c in ("label", "tag", "class"):
                rename_map[df.columns[i]] = "intent"
    if rename_map:
        df = df.rename(columns=rename_map)
    if not {"phrase", "intent"} <= set([c.lower() for c in df.columns]):
        raise ValueError("CSV must have columns: 'phrase', 'intent' (case-insensitive).")
    # unify column names exactly
    df.columns = [c.lower() for c in df.columns]
    df = df[["phrase", "intent"]].dropna()
    df["phrase"] = df["phrase"].astype(str)
    df["intent"] = df["intent"].astype(str).str.upper().str.strip()
    return df

def upsample_min_count(df: pd.DataFrame, target_per_class: int) -> pd.DataFrame:
    groups = df.groupby("intent", group_keys=False)
    up = []
    for label, g in groups:
        n = len(g)
        if n >= target_per_class:
            up.append(g)
        else:
            need = target_per_class - n
            reps = g.sample(n=need, replace=True, random_state=RANDOM_SEED)
            up.append(pd.concat([g, reps], axis=0))
    return pd.concat(up, axis=0).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

def build_vectorizer() -> FeatureUnion:
    # Character n-grams (robust to JP/EN mixed + typos)
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        sublinear_tf=True,
        lowercase=False,
        norm="l2"
    )
    # Word n-grams (adds intent-level semantics)
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b"
    )
    return FeatureUnion([("char", char_vec), ("word", word_vec)])

def print_counts(df: pd.DataFrame, title: str):
    print("\n" + "="*60)
    print(f"{title}")
    counts = df["intent"].value_counts().sort_index()
    for k, v in counts.items():
        print(f"{k:<20} : {v}")
    print("="*60 + "\n")

def make_fallbacks(df: pd.DataFrame, per_intent: int = 20) -> Dict[str, List[str]]:
    # pick top examples per intent for fuzzy fallback
    fallbacks: Dict[str, List[str]] = {}
    for intent, g in df.groupby("intent"):
        ex = g["phrase"].tolist()
        random.shuffle(ex)
        fallbacks[intent] = ex[:per_intent]
    return fallbacks

# --------- Training ----------
def main():
    df = read_dataset(DATASET_PATH)
    print_counts(df, "Intent counts (original)")

    # Normalize text first (and keep normalized in dataset for fallbacks)
    norm = Normalizer()
    df["norm_phrase"] = norm.transform(df["phrase"].tolist())

    # Rebalance
    df_up = df[["norm_phrase", "intent"]].rename(columns={"norm_phrase": "phrase"})
    df_up = upsample_min_count(df_up, TARGET_PER_CLASS)
    print_counts(df_up, f"Intent counts (upsampled to ≥{TARGET_PER_CLASS})")

    X = df_up["phrase"].values
    y = df_up["intent"].values

    # Dev split for evaluation
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=DEV_SPLIT, random_state=RANDOM_SEED)
    train_idx, dev_idx = next(splitter.split(X, y))
    X_train, y_train = X[train_idx], y[train_idx]
    X_dev,   y_dev   = X[dev_idx],   y[dev_idx]

    # Vectorizer
    vec = build_vectorizer()
    X_train_vec = vec.fit_transform(X_train)

    # Base SVM (class_weight balanced) + calibration for probabilities
    base_svc = LinearSVC(
        C=1.0, class_weight="balanced", max_iter=20000
    )
    # hyper-parameter search (small grid)
    grid = GridSearchCV(
        estimator=base_svc,
        param_grid={"C": [0.5, 1.0, 2.0, 5.0]},
        cv=5,
        n_jobs=N_JOBS,
        scoring="f1_weighted",
        refit=True,
        verbose=0,
    )
    grid.fit(X_train_vec, y_train)
    best_svc = grid.best_estimator_

    # Calibrate the best SVC to get predict_proba
    clf = CalibratedClassifierCV(best_svc, method="sigmoid", cv=5)
    clf.fit(X_train_vec, y_train)

    # Evaluate
    X_dev_vec = vec.transform(X_dev)
    y_pred = clf.predict(X_dev_vec)
    acc = accuracy_score(y_dev, y_pred)
    print(f"[EVAL] Accuracy: {acc:.3f}\n")
    print(classification_report(y_dev, y_pred, digits=3))

    # Save artifacts (all picklable)
    labels = sorted(list(df_up["intent"].unique()))
    dump({"normalizer": norm, "vectorizer": vec, "classifier": clf}, MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    # Build fallbacks from ORIGINAL (more variety), but use normalized text
    fb_df = df[["norm_phrase", "intent"]].rename(columns={"norm_phrase": "phrase"})
    fallbacks = make_fallbacks(fb_df, per_intent=40)
    with open(FALLBACKS_PATH, "w", encoding="utf-8") as f:
        json.dump(fallbacks, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved model -> {MODEL_PATH}")
    print(f"[OK] Saved labels -> {LABELS_PATH}")
    print(f"[OK] Saved fallback phrases -> {FALLBACKS_PATH}")

if __name__ == "__main__":
    main()
