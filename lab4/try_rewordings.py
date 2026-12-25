"""Lab 4, exercise 2: does the prediction stay the same when the wording changes?

    python try_rewordings.py --model-dir results

Works on a laptop. Add your own sentences: these are a quick check, not a test set.
"""

import argparse

from intent_classifier import IntentClassifier

SENTENCES = {
    "enable_cloud": [
        "Start uploading the readings.",
        "turn the cloud back on",
        "I want my measurements saved online again.",
        "Please resume sending data to the server.",
    ],
    "disable_cloud": [
        "Stop uploading the readings.",
        "turn the cloud off",
        "Don't send anything online, keep it local.",
        "Please pause the data transmission.",
    ],
    "increase_interval": [
        "Measure less often.",
        "wait longer between readings",
        "Add one second between samples.",
        "Slow down the measurements, please.",
    ],
    "decrease_interval": [
        "Measure more often.",
        "wait less between readings",
        "Take one second off the sampling interval.",
        "Speed up the measurements, please.",
    ],
    "unknown": [
        "Can you play some music?",
        "What is the weather like tomorrow?",
        "Turn on the kitchen lights.",  # similar words, different device
        "What is the temperature now?",  # on topic, but not one of the four actions
    ],
}


def main():
    parser = argparse.ArgumentParser(description="Check the classifier on reworded commands.")
    parser.add_argument("--model-dir", default="results")
    args = parser.parse_args()
    classifier = IntentClassifier(args.model_dir)

    correct = total = 0
    for expected, sentences in SENTENCES.items():
        print(f"\n{expected}")
        for text in sentences:
            intent, confidence = classifier.predict(text)
            ok = intent == expected
            correct += ok
            total += 1
            print(f"  {'ok   ' if ok else 'WRONG'} {confidence:6.1%}  {text}" + ("" if ok else f"  -> {intent}"))
    print(f"\n{correct}/{total} correct")


if __name__ == "__main__":
    main()
