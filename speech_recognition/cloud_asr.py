"""Lab 3, exercise 2: send microphone audio to Whisper on Deepnote.

    python cloud_asr.py --device 1 --url https://<deepnote-address>/predict

The audio callback only puts blocks in a queue. A second thread sends them, so a
slow request never blocks the microphone. Press Q + Enter to stop.
"""

import argparse
import base64
import csv
import queue
import threading
from statistics import median
from time import time

import numpy as np
import requests
import sounddevice as sd
from scipy.signal import resample_poly

MIC_RATE = 48000
WHISPER_RATE = 16000
OUTPUT_CSV = "cloud_latency.csv"

audio_queue = queue.Queue()
STOP = object()  # tells the sender thread to finish


def callback(indata, frames, callback_time, status):
    if status:
        print(f"Audio status: {status}")
    audio_queue.put(indata.copy())  # sounddevice reuses its buffer: copy it


def encode_audio(audio):
    """48 kHz int32 (samples x 1) -> 16 kHz float32, base64-encoded."""
    audio = audio.reshape(-1).astype(np.float32) / 2**31
    audio = resample_poly(audio, up=WHISPER_RATE, down=MIC_RATE).astype(np.float32)
    return base64.b64encode(audio.tobytes()).decode("ascii")


def transcribe(url, audio):
    """Return (text, round-trip time in ms). Encoding is not part of the time."""
    payload = {"input": encode_audio(audio), "sampling_rate": WHISPER_RATE}
    start = time()
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    text = response.json()["output"]
    return text, (time() - start) * 1000


def sender(url, rows):
    while True:
        audio = audio_queue.get()
        if audio is STOP:
            return
        try:
            text, round_trip_ms = transcribe(url, audio)
        except requests.exceptions.RequestException as err:
            print(f"Request failed: {err}")
            continue
        print(f"{text!r}  round trip {round_trip_ms:.1f} ms, blocks waiting: {audio_queue.qsize()}")
        rows.append([text, len(audio) / MIC_RATE, round(round_trip_ms, 1)])


def main():
    parser = argparse.ArgumentParser(description="Cloud ASR client.")
    parser.add_argument("--device", type=int, required=True, help="microphone index from sd.query_devices()")
    parser.add_argument("--url", required=True, help="Deepnote API address, ending in /predict")
    parser.add_argument("--seconds", type=float, default=1.0, help="audio per request (default: 1)")
    args = parser.parse_args()

    rows = []
    thread = threading.Thread(target=sender, args=(args.url, rows))
    thread.start()
    try:
        with sd.InputStream(
            device=args.device,
            channels=1,
            dtype="int32",
            samplerate=MIC_RATE,
            blocksize=int(MIC_RATE * args.seconds),
            callback=callback,
        ):
            while input("Press Q to stop: ").strip().lower() != "q":
                pass
    finally:
        audio_queue.put(STOP)
        thread.join()

    if rows:
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["text", "audio_s", "round_trip_ms"], *rows])
        print(f"{len(rows)} requests, median round trip {median(r[2] for r in rows):.1f} ms -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
