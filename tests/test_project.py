import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from predict import load, predict
from src.evaluate import run, scores
from src.model import ROOT, decode, features


class ProjectTests(unittest.TestCase):
    def test_inputs(self):
        item = {"question": "Force?", "options": ["up", "down"], "grade": "2"}
        text = features(item)
        self.assertEqual(text, features(dict(item, labels=["secret"], id="secret")))
        self.assertIn("down", text)
        self.assertIn("2", text)
        self.assertIn("未知", features({}))

    def test_decoding(self):
        ids = list("abcde")
        self.assertEqual(decode(ids, np.array([0.1, 0.7, 0.3, 0.2, 0.4]), 0.8), ["b"])
        self.assertEqual(decode(ids, np.ones(5), 0.3), ids[:4])

    def test_metric_unobserved_label(self):
        result = scores([["a"]], [["a"]], ["a", "b"])
        self.assertEqual(result, {"micro": 1, "macro": 0.5})

    def test_offline_contract(self):
        tax = (
            json.loads(
                (ROOT / "知识点标注数据集_学生用/label_taxonomy.json").read_text(
                    "utf-8-sig"
                )
            )
            if (ROOT / "知识点标注数据集_学生用/label_taxonomy.json").exists()
            else None
        )
        for subject, (ids, _) in load()["models"].items():
            item = {"question": "Which option is correct?", "subject": subject}
            prediction = predict(item)
            valid = (
                {t["id"] for t in tax if t["subject"] == subject} if tax else set(ids)
            )
            self.assertTrue(set(prediction) <= valid)
            self.assertTrue(1 <= len(prediction) == len(set(prediction)) <= 4)
            self.assertEqual(
                prediction, predict(dict(item, labels=["ignored"], id="ignored"))
            )
        self.assertEqual(predict({"subject": "未知", "question": "x"}), [])
        self.assertEqual(predict({"subject": "数学", "question": " "}), [])

    def test_training_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            tax = [{"id": x, "name": x, "subject": "英语"} for x in "ab"]
            rows = [
                {
                    "question": q,
                    "subject": "英语",
                    "options": [],
                    "id": str(i),
                    "labels": [label],
                }
                for i, (q, label) in enumerate(
                    [
                        ("apple letter", "a"),
                        ("apple word", "a"),
                        ("banana yellow", "b"),
                        ("banana red", "b"),
                    ]
                )
            ]
            for file, obj in [("label_taxonomy", tax), ("tail_labels", ["a"])]:
                (path / (file + ".json")).write_text(json.dumps(obj), "utf-8")
            val = [dict(rows[0], labels=["a", "b"]), rows[-1]]
            for file, items in [("train", rows), ("validation", val)]:
                (path / (file + ".jsonl")).write_text(
                    "\n".join(map(json.dumps, items)), "utf-8"
                )
            result = run(path, path / "reports", path / "model.joblib")
            self.assertEqual(len(result["trials"]), 60)
            self.assertEqual(result["selected"]["multilabel_n"], 1)
            self.assertTrue((path / "reports/metrics.json").is_file())
