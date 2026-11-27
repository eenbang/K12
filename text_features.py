"""训练与载入模型使用同一套题干规范化规则。"""
import re
import unicodedata


def normalize(text):
    # 在全角转换前保留平方语义，避免把 x² 混同于 x2。
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text.replace("²", "^2"))).lower()

