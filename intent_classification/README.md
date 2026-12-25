# Lab 4: intent classification

Instructions: <https://valentinopeluso.github.io/ECAI27/labs/4-training.html>

| File | Exercise | Where |
|---|---|---|
| `data/make_dataset.py` | 1. Build our training and test sentences | Laptop |
| `training.ipynb` | 1. Train and export the model | Colab or laptop |
| `intent_classifier.py` | Shared: text in, intent and confidence out | |
| `try_rewordings.py` | 2. Check the model on reworded commands | Laptop or Pi |
| `voice_intent.py` | 3. Voice command to device action | Pi, or laptop with `--laptop` |

## Setup

On a laptop, in a virtual environment:

```bash
pip install -r requirements.txt
```

The Pi's SD card already has the course packages. If you see
`'Tokenizer' object has no attribute 'encode'`, `tokenizers` is too new: run the command above.

## Exercise 1: train the model

Open `training.ipynb` in
[Google Colab](https://colab.research.google.com/github/Toukennn/Voice-Intent-Classifier/blob/main/lab4/training.ipynb)
or in Jupyter, and run all the cells. It does not need Deepnote.

**The dataset is ours, not the official one.** It follows the lab description (400 training and 200
test sentences, 5 classes), but accuracies are not comparable with the course's. To use the official
data, replace `data/train.jsonl` and `data/test.jsonl` and run the notebook again.

The notebook exports three files, which go here:

```text
lab4/results/
    intent_classifier.onnx
    tokenizer.json
    labels.json
```

The `.onnx` file is not in git because of its size. Share it as a GitHub Release or on a shared drive.

## Exercise 2: test the model

```bash
python try_rewordings.py
```

## Exercise 3: voice control

On a laptop, type commands instead of speaking. The sensor is simulated and nothing is uploaded:

```bash
python voice_intent.py --laptop
```

On the Pi, with the DHT-11, the USB microphone and the Redis database from Lab 2:

```bash
export REDIS_HOST=... REDIS_PORT=... REDIS_PASSWORD=...
python voice_intent.py
```

Use a phone hotspot: eduroam blocks Redis. Never write the password in a file in this repository.

The interval starts at 2 s and moves in steps of 1 s between 1 and 5 s. The lab does not give these
values: they are the ones Homework 2 uses.

## Results

| Command said | Transcript | Intent | Confidence | Correct? |
|---|---|---|---:|---|
| | | | | |

When the intent is wrong, check the transcript first: the error may come from Moonshine.
