# Edge Voice Intent

Voice control for a temperature and humidity monitor, designed to run on a Raspberry Pi 4. Speech
recognition and intent classification run on the device. Only sensor readings go to the cloud, and
a voice command can stop that too.

```mermaid
flowchart LR
    mic([USB microphone]) --> asr[Moonshine<br/>speech recognition]
    asr -- text --> clf[TinyBERT<br/>ONNX Runtime]
    clf -- intent --> state[Monitor settings<br/>cloud on/off, interval]
    dht([DHT-11 sensor]) --> loop[Sensor loop]
    state --> loop
    loop -- if cloud is on --> redis[(Redis TimeSeries)]
```

| Say something like | Intent | Effect |
|---|---|---|
| "Start uploading the readings" | `enable_cloud` | Readings are sent to Redis |
| "Stop uploading the readings" | `disable_cloud` | Readings stay local |
| "Measure less often" | `increase_interval` | One second more between readings |
| "Measure more often" | `decrease_interval` | One second less between readings |
| "Play some music" | `unknown` | Nothing |

## Results

TinyBERT (4 layers, 14.4 M parameters) fine-tuned on 400 sentences, then quantized with ONNX Runtime.
Accuracy is on 200 test sentences whose wordings never appear in training.

| Variant | Accuracy | Size | Compression |
|---|---:|---:|---:|
| FP32 | 79.5% | 57.5 MB | 1.0x |
| **4-bit weight-only** | **78.5%** | **8.7 MB** | **6.6x** |
| Dynamic 8-bit | 46.0% to 79.0%, depending on the processor | 43.7 MB | 1.3x |
| Dynamic 8-bit, reduced range | 79.0% | 43.7 MB | 1.3x |
| Static 8-bit | 69.0% | 43.7 MB | 1.3x |

Measured on Google Colab. Latency and memory on the Raspberry Pi are being measured.

### What the numbers show

- **The embedding table decides the size.** It holds 67% of the weights. The 8-bit settings leave it in
  FP32, while the 4-bit settings include it. That is why 4-bit is five times smaller than 8-bit, not two.
- **The same 8-bit file can score 46% or 79%.** The low score came from Colab, the high one from an x86
  processor with VNNI instructions. The likely cause is that ONNX Runtime
  [saturates 16-bit sums](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
  on x86 processors without VNNI. Accuracy has to be checked on the target hardware.
- **Four operators cause most of the static 8-bit loss.** Leaving the last `MatMul` of each feed-forward
  block in FP32 brings accuracy from 69.5% back to 78.0%, for 4.5 MB more.

## Try it on a laptop

No Raspberry Pi needed: you type the commands, and the sensor is simulated.

1. Train the model with [`training.ipynb` on Google Colab](https://colab.research.google.com/github/Toukennn/edge-voice-intent/blob/main/intent_classification/training.ipynb)
   and unzip the result into `intent_classification/`.
2. Run:

```bash
git clone https://github.com/Toukennn/edge-voice-intent.git
cd edge-voice-intent/intent_classification
pip install -r requirements.txt
python voice_intent.py --laptop
```

## Repository

| Folder | Content |
|---|---|
| [`speech_recognition/`](speech_recognition/) | Audio recording, cloud client for Whisper, streaming transcription with Moonshine, latency logs |
| [`intent_classification/`](intent_classification/) | Dataset generator, training notebook, ONNX inference, the complete voice pipeline |
| [`quantization/`](quantization/) | Four quantization schemes, accuracy check and profiling on the device |
| [`tests/`](tests/) | Tests for the command logic and the dataset: `pip install pytest`, then `pytest` |

## Limitations

- **"More" and "less" are often confused.** 21 of the 40 `decrease_interval` test sentences are read as
  `increase_interval`.
- **Unrelated commands can trigger an action.** On 200 sentences written by someone else, accuracy drops
  to 68.5%: "stop recording audio" is read as "stop the cloud upload".
- **Confidence does not help.** Most wrong predictions are above 90%, so a threshold would not catch them.
- **The training data is synthetic**, generated from templates, and small.
- **The complete pipeline has not been tested on the Raspberry Pi yet**, only with simulated devices.

## Status

- [x] Dataset, training and ONNX export
- [x] Four quantized variants, with error analysis
- [x] Voice pipeline, tested with simulated devices
- [ ] Latency and memory on the Raspberry Pi 4
- [ ] Cloud and edge speech recognition compared on real audio
- [ ] Voice pipeline tested on the Raspberry Pi

## Credits

Built from the labs of [Efficient Computing for AI](https://valentinopeluso.github.io/ECAI27/) at
Politecnico di Torino. The course defines the task, the intents and the quantization schemes, and
provides the profiling script and the quantization notebook that this version corrects and extends.

Models: [TinyBERT](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D),
[Moonshine](https://github.com/moonshine-ai/moonshine),
[Whisper](https://huggingface.co/openai/whisper-tiny.en). Code released under the [MIT license](LICENSE).
