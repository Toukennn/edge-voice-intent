# Intent classification

| File | What it does |
|---|---|
| `data/make_dataset.py` | Generates the 400 training and 200 test sentences |
| `training.ipynb` | Fine-tunes TinyBERT, analyses the errors and exports to ONNX |
| `intent_classifier.py` | Inference with ONNX Runtime |
| `try_rewordings.py` | Quick check on 20 reworded commands |
| `voice_intent.py` | The complete pipeline: voice command to device action |

## Train

Run `training.ipynb` in
[Google Colab](https://colab.research.google.com/github/Toukennn/edge-voice-intent/blob/main/intent_classification/training.ipynb)
or in Jupyter. It creates three files, which belong here:

```text
intent_classification/results/
    intent_classifier.onnx
    tokenizer.json
    labels.json
```

The `.onnx` file is not in git because of its size.

## Run

```bash
pip install -r requirements.txt
python try_rewordings.py
python voice_intent.py --laptop      # typed commands, simulated sensor, no upload
```

On the Raspberry Pi, with a DHT-11 on GPIO 4, a USB microphone and a Redis database with TimeSeries:

```bash
export REDIS_HOST=... REDIS_PORT=... REDIS_PASSWORD=...
python voice_intent.py
```

If you see `'Tokenizer' object has no attribute 'encode'`, `tokenizers` is too new: version 1.0 changed
its interface. `requirements.txt` installs a compatible one.

## Design notes

- **The test set measures new wordings.** Each sentence template is used for training or for testing,
  never both. A random split would put near-copies of the training sentences in the test set.
- **Opposite commands come in pairs.** Many `increase_interval` and `decrease_interval` sentences differ
  by one word, so the model has to look at that word. This helped, but did not solve the problem.
- **The number of epochs is fixed in advance.** The test set is not used to choose it.
- **The interval stays between 1 and 5 seconds**, however many commands are given.
