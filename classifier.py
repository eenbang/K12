"""六类知识点的中期训练与单题预测入口。"""
import argparse
import json
from text_features import normalize
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "demo.csv"
OUT = ROOT / "results"
RULES = {
    "一次函数": ("一次函数", "斜率", "直线y="),
    "二次函数": ("二次函数", "抛物线", "顶点", "对称轴"),
    "一元二次方程": ("二次方程", "判别式", "解方程", "两根"),
    "勾股定理": ("直角边", "斜边", "勾股", "对角线"),
    "概率": ("概率", "随机", "可能性"),
    "平均数": ("平均", "均值", "日均"),
}


def evaluate(y, pred):
    return {kind: float(f1_score(y, pred, average=kind, zero_division=0))
            for kind in ("micro", "macro")}


def labels_as_text(labels, mask):
    return "|".join(name for name, flag in zip(labels, mask) if flag)


def train():
    data = pd.read_csv(DATA)
    if data.isna().any().any() or data.id.duplicated().any():
        raise ValueError("样题字段缺失或编号重复")
    if (data.groupby("family").split.nunique() > 1).any():
        raise ValueError("同一模板族不能跨集合")
    if (data.groupby(data.text.map(normalize)).split.nunique() > 1).any():
        raise ValueError("重复题干跨集合")
    train_rows = data[data.split == "train"]
    val = data[data.split == "val"].copy()
    encoder = MultiLabelBinarizer(classes=sorted(RULES))
    y = encoder.fit_transform(train_rows.labels.str.split("|", regex=False))
    truth = encoder.transform(val.labels.str.split("|", regex=False))
    names = encoder.classes_.tolist()
    baseline = [[any(word in normalize(t) for word in RULES[label]) for label in names] for t in val.text]
    scores = {"baseline": evaluate(truth, baseline), "trials": []}
    best_key = None
    for c in (1.0, 4.0, 12.0):
        pipeline = make_pipeline(
            TfidfVectorizer(preprocessor=normalize, analyzer="char", ngram_range=(1, 3), sublinear_tf=True),
            OneVsRestClassifier(LogisticRegression(C=c, max_iter=500)),
        )
        pipeline.fit(train_rows.text, y)
        probabilities = pipeline.predict_proba(val.text)
        for threshold in (0.25, 0.35, 0.45, 0.55):
            mask = probabilities >= threshold
            metrics = evaluate(truth, mask)
            config = dict(C=c, threshold=threshold, **metrics)
            scores["trials"].append(config)
            key = (metrics["micro"], metrics["macro"])
            if best_key is None or key > best_key:
                best_key = key
                best = dict(pipeline=pipeline, labels=names, threshold=threshold)
                best_pred = mask.copy()
                scores["selected"] = config
    OUT.mkdir(exist_ok=True)
    joblib.dump(best, OUT / "model.joblib")
    val["predicted"] = [labels_as_text(names, row) for row in best_pred]
    val["missed"] = [labels_as_text(names, row) for row in truth.astype(bool) & ~best_pred]
    val["extra"] = [labels_as_text(names, row) for row in ~truth.astype(bool) & best_pred]
    val.to_csv(OUT / "validation.csv", index=False, encoding="utf-8-sig")
    p, r, f, support = precision_recall_fscore_support(truth, best_pred, zero_division=0)
    scores["per_label"] = {name: dict(precision=a, recall=b, f1=h, support=int(s))
                           for name, a, b, h, s in zip(names, p, r, f, support)}
    (OUT / "metrics.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print("验证集关键词规则", scores["baseline"])
    print("验证集所选模型", scores["selected"])


def predict(model, text):
    if not text.strip():
        raise ValueError("请输入题干")
    values = model["pipeline"].predict_proba([text])[0]
    return sorted(zip(model["labels"], values), key=lambda item: -item[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_subparsers(dest="command", required=True)
    args.add_parser("train")
    args.add_parser("predict").add_argument("text")
    opts = parser.parse_args()
    if opts.command == "train":
        train()
    else:
        model = joblib.load(OUT / "model.joblib")
        for label, score in predict(model, opts.text):
            mark = "推荐" if score >= model["threshold"] else ""
            print(f"{label:<8} {score:.3f}  {mark}")


if __name__ == "__main__":
    main()

