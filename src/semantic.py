"""CPU-only frozen BGE encoder for Chinese mathematics questions."""

import json
import os
import re
import struct
from pathlib import Path

import numpy as np
from scipy.special import erf, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

REVISION = "7999e1d3359715c523056ef9478215996d62a620"


def model_directory():
    default = (
        Path.home()
        / ".cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5"
        / "snapshots"
        / REVISION
    )
    return Path(os.environ.get("K12_BGE_DIR", default))


def layer_norm(x, weight, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    return (
        centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-12) * weight
        + bias
    )


class MathEncoder:
    def __init__(self, folder):
        self.vocab = {
            w: i
            for i, w in enumerate((folder / "vocab.txt").read_text("utf8").splitlines())
        }
        self.weights = {}
        with (folder / "model.safetensors").open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size))
            for name, spec in header.items():
                if name == "__metadata__" or spec["dtype"] != "F32":
                    continue
                start, end = spec["data_offsets"]
                stream.seek(8 + header_size + start)
                self.weights[name] = np.frombuffer(
                    stream.read(end - start), dtype="<f4"
                ).reshape(spec["shape"])

    def encode(self, text):
        # Tokenize math operators and Chinese characters separately; cap long items.
        tokens = re.findall(
            r"[a-z]+|[0-9]|[^\s]",
            text.lower().replace(" OPTIONS ", " ").replace("$", ""),
        )
        ids = [
            self.vocab["[CLS]"],
            *(self.vocab.get(t, self.vocab["[UNK]"]) for t in tokens[:158]),
            self.vocab["[SEP]"],
        ]
        return self.encode_ids(ids)

    def encode_ids(self, ids):
        w = self.weights
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][: len(ids)]
            + w["embeddings.token_type_embeddings.weight"][0]
        )
        x = layer_norm(
            x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"]
        )
        for i in range(4):
            prefix = f"encoder.layer.{i}."

            def linear(value, name, prefix=prefix):
                return (
                    value @ w[prefix + name + ".weight"].T + w[prefix + name + ".bias"]
                )

            def norm(value, name, prefix=prefix):
                return layer_norm(
                    value, w[prefix + name + ".weight"], w[prefix + name + ".bias"]
                )

            q, k, v = [
                linear(x, "attention.self." + name)
                .reshape(len(ids), 8, 64)
                .transpose(1, 0, 2)
                for name in ("query", "key", "value")
            ]
            attention = softmax(q @ k.transpose(0, 2, 1) / 8, axis=-1) @ v
            context = attention.transpose(1, 0, 2).reshape(len(ids), 512)
            x = norm(
                x + linear(context, "attention.output.dense"),
                "attention.output.LayerNorm",
            )
            h = linear(x, "intermediate.dense")
            x = norm(
                x
                + linear(
                    h * 0.5 * (1 + erf(h / np.sqrt(np.float32(2)))), "output.dense"
                ),
                "output.LayerNorm",
            )
        return x[0]


class SemanticMath:
    def fit(self, texts, y):
        self.encoder = MathEncoder(model_directory())
        self.lexical = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 4), sublinear_tf=True
        )
        self.training_terms = self.lexical.fit_transform(texts)
        embeddings = self.embed(texts)
        self.center = embeddings.mean(axis=0)
        self.basis = normalize(embeddings - self.center)
        x = self.kernel(self.basis, self.training_terms)
        self.classifier = []
        for target in y.T:
            if target.min() == target.max():
                self.classifier.append(float(target[0]) * 2 - 1)
            else:
                model = LinearSVC(C=1, class_weight="balanced", random_state=42)
                self.classifier.append(model.fit(x, target))
        return self

    def embed(self, texts):
        with threadpool_limits(limits=1, user_api="blas"):
            return np.stack([self.encoder.encode(text) for text in texts])

    def kernel(self, dense, terms):
        return (
            np.exp(2 * (dense @ self.basis.T - 1))
            + (terms @ self.training_terms.T).toarray()
        )

    def predict_proba(self, texts):
        from scipy.special import expit

        x = self.kernel(
            normalize(self.embed(texts) - self.center), self.lexical.transform(texts)
        )
        return expit(
            3
            * np.column_stack(
                [
                    np.full(len(texts), m)
                    if isinstance(m, float)
                    else m.decision_function(x)
                    for m in self.classifier
                ]
            )
        )
