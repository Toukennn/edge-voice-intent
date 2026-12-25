"""Accuracy of the five variants on THIS machine.

    python check_accuracy.py

8-bit models can behave differently from one processor to another, so run it on the Pi too.
Needs quantization/results/ and intent_classification/data/test.jsonl.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSIFIER_DIR = HERE.parent / "intent_classification"
sys.path.insert(0, str(CLASSIFIER_DIR))

from intent_classifier import IntentClassifier  # noqa: E402  (needs the path above)

MODELS = ["intent_classifier", "int4", "dynamic8", "dynamic8_reduced", "static8"]


def main():
    with open(CLASSIFIER_DIR / "data" / "test.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for name in MODELS:
        classifier = IntentClassifier(HERE / "results", f"{name}.onnx")
        correct = sum(classifier.predict(row["text"])[0] == row["label"] for row in rows)
        print(f"{name:20} {100 * correct / len(rows):6.2f} %")


if __name__ == "__main__":
    main()
