from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline


def build(method):
    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        sublinear_tf=True,
        max_features=45000,
    )
    features = char
    if method == "char_word":
        words = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000
        )
        features = FeatureUnion([("char", char), ("word", words)])
    lr = LogisticRegression(
        C=8,
        solver="liblinear",
        random_state=42,
        max_iter=500,
        class_weight="balanced" if method == "balanced" else None,
    )
    return make_pipeline(features, OneVsRestClassifier(lr))
