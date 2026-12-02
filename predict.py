from functools import lru_cache

import joblib

from src.model import MODEL, infer


@lru_cache(maxsize=1)
def load():
    return joblib.load(MODEL)


def predict(item: dict) -> list[str]:
    return infer(load(), item)
