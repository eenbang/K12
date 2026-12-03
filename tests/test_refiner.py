import importlib.util
import pickle
import unittest
from unittest.mock import Mock

import numpy as np

from src.refiner import MathRefiner, refine
from src.semantic import model_directory


class RefinerTests(unittest.TestCase):
    def test_boundary_and_tokenization(self):
        vocab = {
            t: i
            for i, t in enumerate(
                [
                    "[CLS]",
                    "[SEP]",
                    "[UNK]",
                    "角",
                    "cos",
                    "##ine",
                    "OPTIONS",
                    "GRADE",
                    "+",
                ]
            )
        }
        m = MathRefiner(vocab, {"x": np.ones(2)}, np.ones((2, 1)), np.zeros(2))
        m = pickle.loads(pickle.dumps(m))
        self.assertEqual(m.weights["x"].dtype, np.float32)
        self.assertEqual(
            m.token_ids("角 cosine + abc OPTIONS  GRADE "), [0, 3, 4, 5, 8, 2, 6, 7, 1]
        )
        self.assertEqual(len(m.token_ids("角" * 300)), 112)
        m.probabilities = Mock(return_value=np.array([0.2, 0.8]))
        p = np.array([0.50, 0.51])
        res, t = refine(p, "题目", m, 0.45)
        np.testing.assert_allclose(res, [0.35, 0.655])
        self.assertEqual(t, 0.35)
        refine(np.array([0.1, 0.8]), "题目", m, 0.45)
        m.probabilities.assert_called_once()

    def test_loaded_refiner(self):
        from predict import load

        model = load().get("refiners", {}).get("数学")
        if model is None:
            self.skipTest("Current bundle has no math refiner")
        p = model.probabilities("三角形内角和是多少 OPTIONS  GRADE 初一")
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        self.assertEqual(len(p), len(load()["models"]["数学"][0]))

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
        "training dependencies optional",
    )
    def test_local_training_round_trip(self):
        from src.mathcnn import MathCNN
        from src.train_refiner import train

        if not (model_directory() / "model.safetensors").is_file():
            self.skipTest("offline pretrained weights unavailable")
        x = ["角度 OPTIONS  GRADE 初一", "速度 OPTIONS  GRADE 初二"]
        y = np.eye(2, dtype=int)
        for model in (MathCNN().fit(x, y), pickle.loads(pickle.dumps(train(x, y)))):
            p = (
                model.predict_proba(x)[0]
                if isinstance(model, MathCNN)
                else model.probabilities(x[0])
            )
            self.assertTrue(np.isfinite(p).all())
            self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
