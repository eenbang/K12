import unittest
from unittest.mock import MagicMock, patch

import joblib
import numpy as np

from src import app
from src.hierarchy import HierarchicalKernel
from src.mathcnn import MathCNN
from src.model import fit


class IntegrationTests(unittest.TestCase):
    def test_math_training_handoff(self):
        rows = [
            {"subject": "数学", "question": "三角形面积", "labels": ["a"]},
            {"subject": "数学", "question": "圆的周长", "labels": ["b"]},
        ]
        taxonomy = [
            {"subject": "数学", "id": "a", "path": ["几何", "面积"]},
            {"subject": "数学", "id": "b", "path": ["几何", "周长"]},
        ]

        def run_worker(command, *, cwd, check):
            self.assertTrue(check)
            self.assertEqual(command[1:3], ["-m", "src.train_cnn"])
            documents, targets = joblib.load(command[3])
            self.assertIn("三角形面积", documents[0])
            np.testing.assert_array_equal(targets, np.eye(2))
            joblib.dump("exported weights", command[4])

        with patch("subprocess.run", side_effect=run_worker):
            ids, model = fit(rows, taxonomy, "blend")["数学"]
        self.assertEqual(ids, ["a", "b"])
        self.assertEqual(model.cnn, "exported weights")
        self.assertEqual(model.lexical.paths, [["几何", "面积"], ["几何", "周长"]])

    def test_gui_submits_input_and_shows_label_name(self):
        with (
            patch.object(app, "tk") as tk,
            patch.object(app, "ttk") as ttk,
            patch.object(
                app,
                "load",
                return_value={"models": {"英语": None}, "names": {"a": "知识点"}},
            ),
            patch.object(app, "predict", return_value=["a"]) as predict,
        ):
            subject, output = MagicMock(), MagicMock()
            subject.get.return_value = "英语"
            tk.StringVar.side_effect = [subject, output]
            question, options = MagicMock(), MagicMock()
            question.get.return_value = "  question  "
            options.get.return_value = "a\nb"
            tk.Text.side_effect = [question, options]
            ttk.Entry.return_value.get.return_value = "7"
            app.main()
            ttk.Button.call_args.kwargs["command"]()
            predict.assert_called_once_with(
                {
                    "subject": "英语",
                    "question": "question",
                    "grade": "7",
                    "options": ["a", "b"],
                }
            )
            output.set.assert_called_with("a  知识点")

    def test_kernel_preserves_leaf_ids_under_same_parent(self):
        paths = [["数学", "几何", "面积"], ["数学", "几何", "周长"]]
        texts = [
            "triangle area GRADE 1",
            "triangle area GRADE 2",
            "circle perimeter GRADE 1",
            "circle perimeter GRADE 2",
        ]
        y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
        for enabled in (False, True):
            model = HierarchicalKernel(paths, use_grade=enabled).fit(texts, y)
            scores = model.predict_proba(
                ["triangle area GRADE 3", "circle perimeter GRADE 3"]
            )
            np.testing.assert_array_equal(scores.argmax(1), [0, 1])

    def test_cnn_numpy_convolution_padding(self):
        model = MathCNN()
        model.index = {"a": 2}
        model.emb = np.array([[0.0], [1.0], [2.0]])
        model.filters = np.ones((3, 1, 1))
        model.bias = np.zeros(1)
        model.output = np.array([[1.0, -1.0]])
        model.intercept = np.zeros(2)
        probs = model.predict_proba(["a OPTIONS  GRADE ", "b OPTIONS  GRADE "])
        self.assertGreater(probs[0, 0], probs[1, 0])
        np.testing.assert_allclose(probs.sum(1), 1)
