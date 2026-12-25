# Quantization

Compares four post-training quantization schemes on the intent classifier. The results are in the
[main README](../README.md#results).

## 1. Quantize (Colab or laptop)

Train the classifier first, then run `quantization.ipynb`. It creates the four models in `results/`,
measures accuracy and size, and looks for the operators responsible for the static 8-bit loss.

## 2. Measure (Raspberry Pi)

Copy the repository and `quantization/results/` to the Pi. With nothing else running:

```bash
bash profile_all.sh 100       # median latency and memory, 100 repetitions
python check_accuracy.py      # accuracy on this processor
```

`profile_all.sh` downloads the profiling script from the course website. The full reports, with the time
spent in every operator, are saved in `profiles/`.

| Variant | Median latency (ms) | Memory (bytes) | Accuracy on the Pi (%) |
|---|---:|---:|---:|
| FP32 | | | |
| 4-bit weight-only | | | |
| Dynamic 8-bit | | | |
| Dynamic 8-bit, reduced range | | | |
| Static 8-bit | | | |
