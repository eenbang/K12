"""Run the fine-tuned math encoder only when the two leading scores are close."""

import re
import unicodedata

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from src.semantic import MathEncoder


def teacher_text(text):
    grade = text.rpartition(" GRADE ")[2]
    return (
        (grade + " " + text)
        .replace("$", "")
        .replace("\\left", "")
        .replace("\\right", "")
    )


class MathRefiner(MathEncoder):
    def __init__(self, vocab, weights, output, bias):
        self.vocab = vocab
        self.weights = weights
        self.output = output
        self.bias = bias

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.weights = {
            k: v.astype(np.float32, copy=False) for k, v in self.weights.items()
        }

    def __getstate__(self):
        return {
            **self.__dict__,
            "weights": {
                k: v.astype(np.float16, copy=False) for k, v in self.weights.items()
            },
        }

    def token_ids(self, text):
        parts = []
        for ch in teacher_text(text):
            category = unicodedata.category(ch)
            if (
                category in ("Cc", "Cf") or ch in ("\x00", "\ufffd")
            ) and not ch.isspace():
                continue
            if (
                "\u3400" <= ch <= "\u9fff"
                or category.startswith("P")
                or (ch.isascii() and not ch.isalnum() and not ch.isspace())
            ):
                parts.extend((" ", ch, " "))
            else:
                parts.append(ch)
        pieces = []
        for word in re.findall(r"\S+", "".join(parts)):
            if len(word) > 100:
                pieces.append(self.vocab["[UNK]"])
                continue
            offset = 0
            group = []
            while offset < len(word):
                end = len(word)
                while end > offset:
                    piece = ("" if not offset else "##") + word[offset:end]
                    if piece in self.vocab:
                        break
                    end -= 1
                if end == offset:
                    group = [self.vocab["[UNK]"]]
                    break
                group.append(self.vocab[piece])
                offset = end
            pieces.extend(group)
            if len(pieces) >= 110:
                break
        return [self.vocab["[CLS]"], *pieces[:110], self.vocab["[SEP]"]]

    def probabilities(self, text):
        with threadpool_limits(limits=1, user_api="blas"):
            state = self.encode_ids(self.token_ids(text))
            return softmax(self.output @ state + self.bias)


def refine(scores, text, model, threshold):
    if model is not None and len(scores) > 1:
        top = np.partition(scores, -2)[-2:]
        if abs(top[1] - top[0]) < 0.06:
            return 0.5 * scores + 0.5 * model.probabilities(text), 0.35
    return scores, threshold
