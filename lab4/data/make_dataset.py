"""Build our own version of the Lab 4 dataset: 400 training and 200 test sentences, 5 classes.

    python make_dataset.py        writes train.jsonl and test.jsonl next to this file

Sentences come from templates with slots, as the lab describes. Each template belongs to only
one of the two sets, so the test set measures wordings the model has never seen.
This is NOT the official course dataset, so accuracies are not comparable with it.
"""

import json
import random
import re
from pathlib import Path

SEED = 42
TRAIN_PER_CLASS = 80
TEST_PER_CLASS = 40

SLOTS = {
    "data": ["readings", "measurements", "sensor data", "temperature and humidity values", "samples"],
    "device": ["sensor", "monitor", "hygrometer", "humidity sensor", "device"],
    "cloud": ["the cloud", "cloud storage", "the online database", "my cloud account", "the server"],
}

# Every sentence can be said plainly or politely. {s} is the sentence.
FRAMES = ["{s}", "{s}", "please {s}", "{s}, please", "can you {s}?", "could you {s}?", "I want you to {s}"]

TEMPLATES = {
    "enable_cloud": {
        "train": [
            "send the {data} to {cloud}", "start sending {data} to {cloud}", "upload the {data} to {cloud}",
            "turn on cloud uploads", "enable cloud transmission for the {device}", "connect the {device} to {cloud}",
            "save the {data} in {cloud}", "resume uploading the {data}", "switch cloud sync on",
            "activate the cloud connection of the {device}", "back up the {data} to {cloud}",
            "begin storing {data} online", "let the {device} share its {data} online",
            "go back to sending {data} to {cloud}", "sync the {device} with {cloud}", "put the {data} on {cloud}",
        ],
        "test": [
            "start the cloud upload again", "allow the {device} to transmit {data} to {cloud}",
            "store new {data} remotely from now on", "publish the {data} to {cloud}",
            "turn cloud sharing back on for the {device}", "keep an online copy of the {data}",
            "restart the transmission of {data} to {cloud}", "push the {data} to {cloud}",
            "make the {device} go online and send its {data}",
        ],
    },
    "disable_cloud": {
        "train": [
            "stop sending the {data} to {cloud}", "stop uploading {data}", "do not send {data} to {cloud}",
            "turn off cloud uploads", "disable cloud transmission for the {device}",
            "disconnect the {device} from {cloud}", "keep the {data} on the {device} only",
            "pause uploading the {data}", "switch cloud sync off", "deactivate the cloud connection of the {device}",
            "store the {data} locally only", "quit storing {data} online", "don't let the {device} share {data} online",
            "stop syncing the {device} with {cloud}", "keep the {data} local", "no longer upload {data} to {cloud}",
        ],
        "test": [
            "halt the cloud upload", "block the {device} from transmitting {data} to {cloud}",
            "leave new {data} on the {device} from now on", "stop publishing the {data} to {cloud}",
            "turn cloud sharing off for the {device}", "avoid saving {data} remotely",
            "interrupt the transmission of {data} to {cloud}", "never push the {data} to {cloud}",
            "make the {device} go offline and hold its {data}",
        ],
    },
    "increase_interval": {
        "train": [
            "increase the sampling interval", "increase the time between {data}", "take {data} less often",
            "measure less frequently", "wait longer between {data}", "wait one more second between {data}",
            "slow down the {device}", "make the {device} measure more slowly", "reduce the sampling rate",
            "make the interval between {data} longer", "add one second to the sampling interval",
            "let more time pass before the next measurement", "read the {device} less often",
            "lower the frequency of the {data}", "sample at a slower pace", "space the {data} further apart",
        ],
        "test": [
            "extend the pause between {data} by one second", "collect fewer {data} per minute",
            "have the {device} check one second less often", "leave a bigger gap between {data}",
            "raise the delay between two {data}", "decrease the measuring frequency of the {device}",
            "let the {device} rest longer before it measures again", "make the {device} take its time between {data}",
            "lengthen the measurement period of the {device}",
        ],
    },
    "decrease_interval": {
        "train": [
            "decrease the sampling interval", "decrease the time between {data}", "take {data} more often",
            "measure more frequently", "wait less between {data}", "wait one second less between {data}",
            "speed up the {device}", "make the {device} measure faster", "increase the sampling rate",
            "make the interval between {data} shorter", "remove one second from the sampling interval",
            "let less time pass before the next measurement", "read the {device} more often",
            "raise the frequency of the {data}", "sample at a faster pace", "bring the {data} closer together in time",
        ],
        "test": [
            "cut the pause between {data} by one second", "collect more {data} per minute",
            "have the {device} check one second more often", "leave a smaller gap between {data}",
            "lower the delay between two {data}", "increase the measuring frequency of the {device}",
            "let the {device} rest less before it measures again", "make the {device} hurry between {data}",
            "shorten the measurement period of the {device}",
        ],
    },
    # Half of these mention the device or the cloud without asking for a supported action.
    "unknown": {
        "train": [
            "turn off the {device}", "restart the {device}", "show me the latest {data}",
            "delete the old {data} from {cloud}", "tell me the battery level of the {device}",
            "calibrate the {device}", "turn on the display of the {device}", "change the name of the {device}",
            "download the {data} from {cloud}", "set an alarm if the humidity goes above sixty percent",
            "connect the {device} to the Wi-Fi", "tell me the average temperature of today",
            "check how much space is left in {cloud}", "update the software of the {device}",
            "increase the brightness of the screen", "decrease the volume",
            "play some jazz", "turn on the living room lights", "set a timer for ten minutes",
            "tell me a joke", "call my sister", "order a pizza", "open the garage door", "translate this sentence",
            "wake me up at seven", "read my messages", "find a restaurant nearby", "add milk to the shopping list",
            "start the washing machine", "book a train ticket", "close the kitchen window", "lower the heating",
        ],
        "test": [
            "reset the {device} to factory settings", "tell me what the {data} mean",
            "change the password of {cloud}", "switch the {device} to Fahrenheit", "print the {data} of last week",
            "mute the {device} alarm", "tell me if the {device} is working", "compare the {data} of the two rooms",
            "increase the temperature in the bedroom", "stop the music", "send an email to my boss",
            "remind me to water the plants", "turn off the television", "lock the front door",
            "start the coffee machine", "tell me the football results", "take a photo", "skip this song",
        ],
    },
}


def normalize(text):
    """Used to detect duplicates: ignores case and punctuation."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("-", " ")).strip()


def fill(template, rng):
    text = template.format(**{name: rng.choice(values) for name, values in SLOTS.items()})
    text = rng.choice(FRAMES).format(s=text)
    if rng.random() < 0.5:  # written style: capital letter and final punctuation
        text = text[0].upper() + text[1:]
        return text if text[-1] == "?" else text + "."
    return re.sub(r"[?,.]", "", text)  # plain style, as in a raw transcript


def make_split(templates, count, label, seen, rng):
    """Go through the templates in turn, so each one gives about the same number of sentences."""
    rows, turn = [], 0
    while len(rows) < count:
        text = fill(templates[turn % len(templates)], rng)
        turn += 1
        if turn > 100 * count:
            raise RuntimeError(f"not enough different sentences for {label}")
        if normalize(text) not in seen:
            seen.add(normalize(text))
            rows.append({"text": text, "label": label})
    return rows


def main():
    rng = random.Random(SEED)
    seen = set()
    here = Path(__file__).resolve().parent
    for split, count in (("train", TRAIN_PER_CLASS), ("test", TEST_PER_CLASS)):
        rows = []
        for label, templates in TEMPLATES.items():
            rows += make_split(templates[split], count, label, seen, rng)
        rng.shuffle(rows)
        with open(here / f"{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{split}.jsonl: {len(rows)} sentences, {count} per class")


if __name__ == "__main__":
    main()
