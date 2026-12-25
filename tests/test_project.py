"""Tests that need neither a trained model nor a Raspberry Pi. Run `pytest` from the repository root."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

CLASSIFIER_DIR = Path(__file__).resolve().parent.parent / "intent_classification"
sys.path[:0] = [str(CLASSIFIER_DIR), str(CLASSIFIER_DIR / "data")]

from make_dataset import TEMPLATES, normalize  # noqa: E402
from voice_intent import MAX_INTERVAL, MIN_INTERVAL, Monitor, handle_command  # noqa: E402


def load(split):
    with open(CLASSIFIER_DIR / "data" / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class FakeClassifier:
    def __init__(self, intent):
        self.intent = intent
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        return self.intent, 1.0


def test_cloud_commands_can_be_repeated():
    monitor = Monitor()
    for intent, expected in [("disable_cloud", False), ("disable_cloud", False), ("enable_cloud", True)]:
        monitor.apply(intent)
        assert monitor.cloud_enabled is expected


@pytest.mark.parametrize("intent, limit", [("increase_interval", MAX_INTERVAL), ("decrease_interval", MIN_INTERVAL)])
def test_interval_stops_at_the_limit(intent, limit):
    monitor = Monitor()
    for _ in range(10):
        monitor.apply(intent)
    assert monitor.interval == limit


def test_unknown_changes_nothing():
    monitor = Monitor()
    before = vars(monitor).copy()
    monitor.apply("unknown")
    assert vars(monitor) == before


def test_empty_transcript_is_ignored():
    classifier = FakeClassifier("disable_cloud")
    monitor = Monitor()
    handle_command("   ", classifier, monitor)
    assert classifier.calls == 0 and monitor.cloud_enabled


def test_command_reaches_the_monitor():
    monitor = Monitor()
    handle_command("Stop uploading.", FakeClassifier("disable_cloud"), monitor)
    assert not monitor.cloud_enabled


@pytest.mark.parametrize("split, per_class", [("train", 80), ("test", 40)])
def test_dataset_is_balanced(split, per_class):
    assert Counter(row["label"] for row in load(split)) == {label: per_class for label in TEMPLATES}


def test_no_sentence_or_template_is_in_both_sets():
    train, test = ({normalize(row["text"]) for row in load(split)} for split in ("train", "test"))
    assert not train & test
    for templates in TEMPLATES.values():
        assert not set(templates["train"]) & set(templates["test"])
