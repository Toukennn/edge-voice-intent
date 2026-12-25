"""Lab 3, exercise 1: record one-second WAV files from the USB microphone.

    python record_audio.py --device 1

Press P + Enter to pause or resume saving, Q + Enter to stop.
"""

import argparse
from pathlib import Path
from time import time

import sounddevice as sd
from scipy.io.wavfile import write

SAMPLE_RATE = 48000  # native rate of most USB microphones
OUTPUT_DIR = Path("recordings")

store_audio = True


def callback(indata, frames, callback_time, status):
    """Called by sounddevice, in its own thread, once per audio block."""
    if status:
        print(f"Audio status: {status}")
    if store_audio:
        path = OUTPUT_DIR / f"{time()}.wav"
        write(path, SAMPLE_RATE, indata)
        print(f"{path}  {path.stat().st_size / 1024:.2f} KB")


def main():
    global store_audio

    parser = argparse.ArgumentParser(description="Record one-second WAV files.")
    parser.add_argument("--device", type=int, required=True, help="microphone index from sd.query_devices()")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    with sd.InputStream(
        device=args.device,
        channels=1,
        dtype="int32",
        samplerate=SAMPLE_RATE,
        blocksize=SAMPLE_RATE,  # one second of audio per callback
        callback=callback,
    ):
        while True:
            key = input("Press Q to stop or P to pause/resume saving: ").strip().lower()
            if key == "q":
                print("Stop recording.")
                break
            if key == "p":
                store_audio = not store_audio
                print("Saving resumed." if store_audio else "Saving paused.")


if __name__ == "__main__":
    main()
