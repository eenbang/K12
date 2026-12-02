import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
import psutil
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from threadpoolctl import threadpool_limits

from src.model import MODEL, ROOT, decode, features, fit, infer


def scores(truth, pred, ids):
    allowed = set(ids)
    enc = MultiLabelBinarizer(classes=ids).fit([[]])
    a, b = [
        enc.transform([allowed.intersection(row) for row in rows])
        for rows in (truth, pred)
    ]
    return {
        k: float(f1_score(a, b, average=k, zero_division=0)) for k in ("micro", "macro")
    }


def measure(rows, pred, taxonomy, tail):
    truth = [r["labels"] for r in rows]
    ids = [t["id"] for t in taxonomy]
    out = scores(truth, pred, ids)
    out["tail_macro"] = scores(truth, pred, tail)["macro"]
    out["subjects"] = {}
    for subject in sorted({t["subject"] for t in taxonomy}):
        ix = [i for i, r in enumerate(rows) if r["subject"] == subject]
        tags = [t["id"] for t in taxonomy if t["subject"] == subject]
        out["subjects"][subject] = scores(
            [truth[i] for i in ix], [pred[i] for i in ix], tags
        )
    ix = [i for i, labels in enumerate(truth) if len(labels) > 1]
    out["multilabel_n"] = len(ix)
    out["multilabel_micro"] = (
        scores([truth[i] for i in ix], [pred[i] for i in ix], ids)["micro"]
        if ix
        else None
    )
    return out


def run(data, reports, model_file):
    start = perf_counter()
    train, val = [
        [
            json.loads(line)
            for line in (data / filename).read_text("utf-8-sig").splitlines()
            if line.strip()
        ]
        for filename in ("train.jsonl", "validation.jsonl")
    ]
    taxonomy, tail = [
        json.loads((data / filename).read_text("utf-8-sig"))
        for filename in ("label_taxonomy.json", "tail_labels.json")
    ]
    trials = []
    best = {}
    choices = {}
    predictions = [None] * len(val)
    bundle = {
        "models": {},
        "thresholds": {},
        "names": {t["id"]: t["name"] for t in taxonomy},
    }
    for method in ("char", "char_word", "balanced"):
        models = fit(train, taxonomy, method)
        raw = [None] * len(val)
        for subject, (ids, pipeline) in models.items():
            ix = [i for i, row in enumerate(val) if row["subject"] == subject]
            prob = pipeline.predict_proba([features(val[i]) for i in ix])
            for i, p in zip(ix, prob):
                raw[i] = (ids, p)
        for threshold in (0.15, 0.30, 0.50):
            pred = [decode(ids, p, threshold) for ids, p in raw]
            metrics = measure(val, pred, taxonomy, tail)
            trial = dict(method=method, threshold=threshold, **metrics)
            trials.append(trial)
            for subject, score in metrics["subjects"].items():
                key = (score["micro"], score["macro"])
                if subject not in best or key > best[subject]:
                    best[subject] = key
                    choices[subject] = {"method": method, "threshold": threshold}
                    bundle["models"][subject] = models[subject]
                    bundle["thresholds"][subject] = threshold
                    for i, row in enumerate(val):
                        if row["subject"] == subject:
                            predictions[i] = pred[i]
    selected = dict(choices=choices, **measure(val, predictions, taxonomy, tail))
    joblib.dump(bundle, model_file, compress=3)
    t = perf_counter()
    loaded = joblib.load(model_file)
    load_ms = (perf_counter() - t) * 1000
    for row in val[:20]:
        infer(loaded, row)
    times = []
    for row in val:
        t = perf_counter()
        infer(loaded, row)
        times.append((perf_counter() - t) * 1000)
    errors = []
    names = {t["id"]: t["name"] for t in taxonomy}
    for row, pred in zip(val, predictions):
        missed = sorted(set(row["labels"]) - set(pred))
        extra = sorted(set(pred) - set(row["labels"]))
        if missed or extra:
            errors.append(
                {
                    "id": row["id"],
                    "subject": row["subject"],
                    "question": row["question"],
                    "missed": [names[i] for i in missed],
                    "extra": [names[i] for i in extra],
                    "truth": row["labels"],
                    "predicted": pred,
                }
            )
    output = {
        "train": len(train),
        "validation": len(val),
        "trials": trials,
        "selected": selected,
        "errors": len(errors),
        "environment": platform.platform(),
        "cpu": platform.processor(),
        "load_ms": load_ms,
        "median_ms": median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "elapsed_s": perf_counter() - start,
        "rss_mib": psutil.Process().memory_info().rss / 2**20,
        "model_mib": model_file.stat().st_size / 2**20,
    }
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), "utf-8"
    )
    (reports / "errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2), "utf-8"
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "知识点标注数据集_学生用")
    with threadpool_limits(limits=1):
        result = run(parser.parse_args().data, ROOT / "reports", MODEL)
    print(result["selected"])
