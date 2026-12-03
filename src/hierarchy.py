import re
from collections import Counter

import numpy as np
from scipy.linalg import solve
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer


def plain(text):
    return re.sub(
        r"[0-9]+",
        "#",
        text.lower().replace("$", "").replace("\\left", "").replace("\\right", ""),
    )


def stem(text):
    return plain(text.partition(" OPTIONS ")[0].split("\n")[0])


def structure(texts):
    result = []
    for text in texts:
        body, _, grade = text.rpartition(" GRADE ")
        question, _, options = body.partition(" OPTIONS ")
        row = {"grade=" + grade: 1, "length=" + str(len(question).bit_length()): 0.6}
        for prefix, part in [("q", question), ("o", options)]:
            for symbol, count in Counter(
                re.findall(r"\\[a-zA-Z]+|[+*/=<>%]|[年月日时分秒]|[几何角体数]", part)
            ).items():
                row[prefix + symbol] = min(count, 4) ** 0.5
        result.append(row)
    return result


class HierarchicalKernel:
    """Regularized supervised kernel model, with shared targets for taxonomy branches."""

    def __init__(self, paths, use_grade=False):
        self.use_grade = use_grade
        self.paths = paths

    def fit(self, texts, targets):
        self.vectorizer = FeatureUnion(
            [
                (
                    "full",
                    TfidfVectorizer(
                        preprocessor=plain,
                        analyzer="char",
                        ngram_range=(1, 4),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "stem",
                    TfidfVectorizer(
                        preprocessor=stem,
                        analyzer="char",
                        ngram_range=(1, 5),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "structure",
                    make_pipeline(
                        FunctionTransformer(structure), DictVectorizer(), Normalizer()
                    ),
                ),
            ],
            transformer_weights={
                "full": 0.6**0.5,
                "stem": 0.3**0.5,
                "structure": 0.1**0.5,
            },
        )
        self.basis = self.vectorizer.fit_transform(texts)
        branches = sorted({tuple(path[:2]) for path in self.paths})
        self.parents = np.array(
            [branches.index(tuple(path[:2])) for path in self.paths]
        )
        coarse = np.column_stack(
            [targets[:, self.parents == i].max(axis=1) for i in range(len(branches))]
        )
        labels = np.column_stack([targets, coarse])
        self.grades = np.asarray([s.rpartition(" GRADE ")[2] for s in texts])
        kernel = self.kernel(self.basis, self.grades)
        kernel.flat[:: len(texts) + 1] += 0.15
        self.coef = solve(kernel, labels, assume_a="pos")
        self.prior = (labels.sum(axis=0) + 1) / (len(labels) + 2)
        return self

    def kernel(self, x, grades):
        cosine = (x @ self.basis.T).toarray()
        similarity = 0.6 * cosine + 0.4 * cosine**3
        if self.use_grade:
            similarity *= 0.25 + 0.75 * (np.asarray(grades)[:, None] == self.grades)
        return similarity

    def predict_proba(self, texts):
        scores = (
            self.kernel(
                self.vectorizer.transform(texts),
                [s.rpartition(" GRADE ")[2] for s in texts],
            )
            @ self.coef
        )
        n = len(self.paths)
        leaf = scores[:, :n] / self.prior[:n] ** 0.22
        branch = np.maximum(scores[:, n:], 0.02) / self.prior[n:] ** 0.35
        return expit(6 * (leaf * branch[:, self.parents] ** 0.35 - 0.5))
