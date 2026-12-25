"""Intent classifier shared by the Lab 4 scripts: text in, intent and confidence out."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class IntentClassifier:
    """Loads the model once, so each command only pays for inference."""

    def __init__(self, model_dir="results", model_name="intent_classifier.onnx"):
        model_dir = Path(model_dir)
        for name in (model_name, "tokenizer.json", "labels.json"):
            if not (model_dir / name).is_file():
                raise SystemExit(f"Missing {model_dir / name}: copy it from the Lab 4 training notebook.")
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.session = ort.InferenceSession(str(model_dir / model_name), providers=["CPUExecutionProvider"])

    def predict(self, text):
        """Return (intent, confidence between 0 and 1)."""
        encoded = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        }
        logits = self.session.run(["logits"], inputs)[0][0]
        exp = np.exp(logits - logits.max())  # subtracting the max avoids overflow
        probabilities = exp / exp.sum()
        best = int(probabilities.argmax())
        return self.labels[best], float(probabilities[best])
