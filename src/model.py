import unicodedata
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from baseline.model import build

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src" / "weights.joblib"


def features(item):
    question = item.get("question", "")
    options = " ".join(item.get("options") or [])
    grade = item.get("grade") or "未知"
    return unicodedata.normalize("NFKC", f"{question} OPTIONS {options} GRADE {grade}")


def fit(rows, taxonomy, method):
    models = {}
    for subject in sorted({tag["subject"] for tag in taxonomy}):
        ids = sorted(tag["id"] for tag in taxonomy if tag["subject"] == subject)
        examples = [r for r in rows if r["subject"] == subject]
        y = MultiLabelBinarizer(classes=ids).fit_transform(
            [r["labels"] for r in examples]
        )
        pipeline = build(method)
        pipeline.fit([features(r) for r in examples], y)
        models[subject] = (ids, pipeline)
    return models


def decode(ids, probs, threshold):
    order = np.argsort(-probs, kind="stable")[:4]
    return [ids[i] for i in order if probs[i] >= threshold] or [ids[order[0]]]


def infer(bundle, item):
    subject = item.get("subject")
    if subject not in bundle["models"] or not str(item.get("question") or "").strip():
        return []
    ids, pipeline = bundle["models"][subject]
    probs = pipeline.predict_proba([features(item)])[0]
    return decode(ids, probs, bundle["thresholds"][subject])
