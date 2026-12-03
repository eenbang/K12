"""Small supervised convolutional classifier initialized from BGE token embeddings."""

import re

import numpy as np
from scipy.special import softmax

from src.semantic import MathEncoder, model_directory


def tokens(text):
    question, _, rest = text.partition(" OPTIONS ")
    options, _, grade = rest.rpartition(" GRADE ")
    text = grade + " " + question + " " + options
    return re.findall(r"[a-z]+|\d+|[^\s${}]", text.lower())[:192]


class MathCNN:
    def transform(self, texts):
        rows = np.zeros((len(texts), 192), dtype=np.int64)
        for row, text in zip(rows, texts):
            seq = [self.index.get(t, 1) for t in tokens(text)]
            row[: len(seq)] = seq
        return rows

    def fit(self, texts, y):
        import torch
        from torch import nn

        torch.set_num_threads(4)
        torch.manual_seed(42)
        encoder = MathEncoder(model_directory())
        words = sorted({t for text in texts for t in tokens(text)})
        self.index = {w: i + 2 for i, w in enumerate(words)}
        pretrained = encoder.weights["embeddings.word_embeddings.weight"]
        ids = [0, encoder.vocab["[UNK]"]] + [
            encoder.vocab.get(w, encoder.vocab["[UNK]"]) for w in words
        ]
        init = pretrained[ids].copy()
        init[0] = 0
        embedding = nn.Embedding.from_pretrained(
            torch.tensor(init), freeze=False, padding_idx=0
        )
        conv = nn.Conv1d(init.shape[1], 128, 3, padding=1)
        head = nn.Linear(128, y.shape[1])
        frequency = torch.tensor(y.sum(axis=0), dtype=torch.float32).clamp(min=1)
        inputs = torch.tensor(self.transform(texts))
        targets = torch.tensor(
            y / np.maximum(y.sum(axis=1, keepdims=True), 1), dtype=torch.float32
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": embedding.parameters(), "lr": 0.0007},
                {
                    "params": list(conv.parameters()) + list(head.parameters()),
                    "lr": 0.002,
                },
            ]
        )
        for _ in range(30):
            for ix in torch.randperm(len(texts)).split(48):
                ids = inputs[ix]
                used = max(1, int((ids != 0).sum(1).max()))
                feats = conv(embedding(ids[:, :used]).transpose(1, 2)).relu()
                feats = feats.masked_fill(ids[:, :used].unsqueeze(1) == 0, 0).amax(
                    dim=2
                )
                logits = head(nn.functional.dropout(feats, p=0.3, training=True))
                loss = (
                    -(targets[ix] * (logits + 0.5 * frequency.log()).log_softmax(1))
                    .sum(1)
                    .mean()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.emb = embedding.weight.detach().numpy()
        self.filters = conv.weight.detach().numpy().transpose(2, 1, 0).copy()
        self.bias = conv.bias.detach().numpy()
        self.output = head.weight.detach().numpy().T.copy()
        self.intercept = head.bias.detach().numpy()
        return self

    def predict_proba(self, texts):
        scores = []
        for row in self.transform(texts):
            n = max(1, np.count_nonzero(row))
            x = np.pad(self.emb[row[:n]], ((1, 1), (0, 0)))
            feats = self.bias + sum(
                x[i : i + n] @ w for i, w in enumerate(self.filters)
            )
            scores.append(
                np.maximum(feats.max(axis=0), 0) @ self.output + self.intercept
            )
        return softmax(scores, axis=1)


class MathBlend:
    def __init__(self, lexical):
        self.lexical = lexical

    def fit(self, texts, targets):
        self.lexical.fit(texts, targets)
        self.cnn = train_external("src.train_cnn", texts, targets)
        return self

    def predict_proba(self, texts):
        return 0.75 * self.lexical.predict_proba(texts) + 0.25 * self.cnn.predict_proba(
            texts
        )


def train_external(module, texts, targets):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import joblib

    # Training may use a separate interpreter with CPU PyTorch installed.
    with TemporaryDirectory() as work:
        source = Path(work) / "inputs.joblib"
        dest = Path(work) / "cnn.joblib"
        joblib.dump((texts, targets), source)
        subprocess.run(
            [
                os.environ.get("K12_TORCH_PYTHON", sys.executable),
                "-m",
                module,
                str(source),
                str(dest),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        return joblib.load(dest)
