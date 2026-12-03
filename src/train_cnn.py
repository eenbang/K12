import sys

import joblib

from src.mathcnn import MathCNN

if __name__ == "__main__":
    texts, targets = joblib.load(sys.argv[1])
    joblib.dump(MathCNN().fit(texts, targets), sys.argv[2])
