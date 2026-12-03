import unicodedata
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from baseline.model import build
from src.hierarchy import HierarchicalKernel
from src.mathcnn import MathBlend
from src.refiner import refine
from src.semantic import SemanticMath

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
        if method in ("hierarchy", "blend"):
            paths = {tag["id"]: tag.get("path") or [tag["subject"]] for tag in taxonomy}
            pipeline = HierarchicalKernel(
                [paths[i] for i in ids],
                use_grade=method == "blend" and subject != "数学",
            )
            if method == "blend" and subject == "数学":
                pipeline = MathBlend(pipeline)
        elif method == "semantic" and subject == "数学":
            pipeline = SemanticMath()
        else:
            pipeline = build("char_word" if method == "semantic" else method)
        pipeline.fit([features(r) for r in examples], y)
        models[subject] = (ids, pipeline)
    return models


def grade_factors(rows, ids):
    """Shrink grade-specific label frequencies toward the subject prior."""
    enc = MultiLabelBinarizer(classes=ids).fit([[]])
    y = enc.transform([r["labels"] for r in rows])
    prior = (y.sum(axis=0) + 1) / (len(rows) + 2)
    grades = np.asarray([r.get("grade") or "未知" for r in rows])
    factors = {}
    for grade in np.unique(grades):
        mask = grades == grade
        rates = (y[mask].sum(axis=0) + 16 * prior) / (mask.sum() + 16)
        factors[grade] = np.sqrt(rates / prior)
    return factors


def adjust(probs, grade, factors):
    multiplier = factors.get(grade or "未知", 1.0)
    return probs * multiplier / (1 - probs + probs * multiplier)


def decode(ids, probs, threshold):
    order = np.argsort(-probs, kind="stable")[:4]
    return [ids[i] for i in order if probs[i] >= threshold] or [ids[order[0]]]


def infer(bundle, item):
    subject = item.get("subject")
    if subject not in bundle["models"] or not str(item.get("question") or "").strip():
        return []
    ids, pipeline = bundle["models"][subject]
    probs = pipeline.predict_proba([features(item)])[0]
    probs = adjust(probs, item.get("grade"), bundle.get("grades", {}).get(subject, {}))
    probs, threshold = refine(
        probs,
        features(item),
        bundle.get("refiners", {}).get(subject),
        bundle["thresholds"][subject],
    )
    return decode(ids, probs, threshold)
