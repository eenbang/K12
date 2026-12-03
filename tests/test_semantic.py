import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.model import adjust, grade_factors
from src.semantic import MathEncoder, SemanticMath


class SemanticTests(unittest.TestCase):
    def test_weight_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "vocab.txt").write_text("[UNK]\n中\n", encoding="utf8")
            header = json.dumps(
                {
                    "__metadata__": {},
                    "sample": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                }
            ).encode()
            (folder / "model.safetensors").write_bytes(
                struct.pack("<Q", len(header))
                + header
                + np.array([1, 2], "<f4").tobytes()
            )
            encoder = MathEncoder(folder)
            np.testing.assert_array_equal(encoder.weights["sample"], [1, 2])
            self.assertEqual(encoder.vocab["中"], 1)

    def test_supervised_math_scores(self):
        with patch("src.semantic.MathEncoder") as encoder:
            encoder.return_value.encode.side_effect = lambda text: np.array(
                [float("triangle" in text), float("sum" in text)]
            )
            texts = ["triangle side", "triangle area", "sum integers", "sum terms"]
            y = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 1, 1]])
            model = SemanticMath().fit(texts, y)
            p = model.predict_proba(["triangle angles"])[0]
            self.assertGreater(p[0], p[1])
            self.assertGreater(p[2], 0.9)

    def test_grade_prior_fallback(self):
        rows = [{"grade": "一", "labels": ["a"]}, {"grade": "二", "labels": ["b"]}]
        priors = grade_factors(rows, ["a", "b"])
        p = np.array([0.5, 0.5])
        np.testing.assert_allclose(adjust(p, "新年级", priors), p)
        self.assertGreater(adjust(p, "一", priors)[0], 0.5)
