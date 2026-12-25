# Lab 3: speech recognition, cloud vs. edge

Instructions: <https://valentinopeluso.github.io/ECAI27/labs/3-asr.html>

Run everything on the Raspberry Pi, from this folder. First find the index of the USB microphone:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

The commands below use index 1: replace it with yours.

## 1. Record audio

```bash
python record_audio.py --device 1
```

Saves one-second WAV files in `recordings/`. Play a few back before going on.

## 2. Cloud: Whisper on Deepnote

1. Download `4.2-tts_api.py` and the server notebook from the lab page, and upload both to a private
   Deepnote project.
2. In `4.2-tts_api.py`, change `skip_special_tokens=False` to `True`. Otherwise Whisper's control
   tokens end up in the transcript.
3. Turn on **Incoming connections**, run the notebook and copy the API address.
4. On the Pi:

```bash
python cloud_asr.py --device 1 --url https://<deepnote-address>/predict
python cloud_asr.py --device 1 --url https://<deepnote-address>/predict --seconds 3
```

One-second blocks (the lab's setting) cut words in half. Compare them with `--seconds 3`.
Each run overwrites `cloud_latency.csv`: rename it to keep it.

If "blocks waiting" keeps growing, the cloud is slower than real time.

## 3. Edge: Moonshine

```bash
python moonshine_asr.py
```

Add `--device 1` if it listens to the wrong microphone. Results go to `edge_latency.csv`.

## Results

Say the same commands in both tests, with nobody else using the Pi.

| | Cloud, 1 s | Cloud, 3 s | Edge (Moonshine) |
|---|---:|---:|---:|
| Median round trip (ms) | | | n/a |
| Median first partial text (ms) | n/a | n/a | |
| Median finalization (ms) | n/a | n/a | |
| Transcripts correct (out of 10) | | | |

These latencies do not measure the same thing. The cloud round trip starts only after the whole
block has been recorded, so the user also waits up to one block. First partial text starts when
Moonshine detects speech, while the user is still talking.

## Discussion

To write after the measurements: responsiveness, behaviour without a network, privacy, accuracy.
