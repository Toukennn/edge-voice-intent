# Lab 5: model quantization

Instructions: <https://valentinopeluso.github.io/ECAI27/labs/5-model-quantization.html>

## 1. Quantize (Colab or laptop)

Lab 4 comes first: `quantization.ipynb` needs the three files in `lab4/results/`. It creates the four
quantized models in `lab5/results/` and prints the table with accuracy and storage filled in.

## 2. Profile (Raspberry Pi)

Copy `lab5/results/` to the Pi, make sure nobody else is using the board, then:

```bash
bash profile_all.sh
```

It prints latency and RAM for each model. The full reports, with the time spent in every operator,
are in `profiles/`. For Homework 2 use 100 repetitions: `bash profile_all.sh 100`.

Then check the accuracy on the Pi itself:

```bash
python check_accuracy.py
```

This matters for the 8-bit variants. The same Dynamic 8-bit file scored 36.5% on Colab and 75.5% on
another x86 processor that has VNNI instructions. The Pi is the machine that counts.

## 3. Results

Latency and RAM must come from the Pi: a laptop processor ranks the variants differently.

| Variant | Accuracy (%) | Change vs. FP32 (pp) | Storage (bytes) | Median latency (ms) | RAM (bytes) |
|---|---:|---:|---:|---:|---:|
| FP32 | | | | | |
| 4-bit weight-only | | | | | |
| Dynamic 8-bit | | | | | |
| Dynamic 8-bit (reduce range) | | | | | |
| Static INT8 | | | | | |

## Questions to answer

- Why are the 8-bit files much larger than the 4-bit one? Look at which operators each scheme covers.
- Which variant is fastest on the Pi, and which operators take most of the time?
- Does reduced range change anything on an ARM processor?
- Why does Static INT8 lose accuracy? See section 5 of the notebook.
