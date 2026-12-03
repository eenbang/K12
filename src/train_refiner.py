"""Fine-tune BGE on math training rows, then export a NumPy inference model."""

import sys

import joblib
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.refiner import MathRefiner, teacher_text
from src.semantic import model_directory


def export_model(model, head, vocab):
    weights = {
        k: v.detach().cpu().numpy().astype("float16")
        for k, v in model.state_dict().items()
        if k.startswith(("embeddings.", "encoder.")) and v.is_floating_point()
    }
    return MathRefiner(
        vocab, weights, head.weight.detach().numpy(), head.bias.detach().numpy()
    )


def train(texts, y):
    torch.set_num_threads(5)
    torch.manual_seed(42)
    folder = model_directory()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True)
    y = torch.tensor(y, dtype=torch.float32)
    head = nn.Linear(512, y.shape[1])
    prior = y.sum(0).clamp(min=1).log()
    target = y / y.sum(1, keepdims=True)
    optim = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": 3e-5},
            {"params": head.parameters(), "lr": 0.001},
        ]
    )
    model.embeddings.requires_grad_(False)
    for _ in range(10):
        model.train()
        for ix in torch.randperm(len(texts)).split(24):
            batch = tok(
                [teacher_text(texts[i]) for i in ix],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=112,
            )
            rep = model(**batch).last_hidden_state[:, 0]
            loss = (
                -(target[ix] * (head(rep) + 0.5 * prior).log_softmax(1)).sum(1).mean()
            )
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
    return export_model(model, head, tok.get_vocab())


if __name__ == "__main__":
    texts, y = joblib.load(sys.argv[1])
    joblib.dump(train(texts, y), sys.argv[2], compress=1)
