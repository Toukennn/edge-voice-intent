"""Edge speech recognition: streaming transcription on the Raspberry Pi.

    python moonshine_asr.py

Prints partial text while you speak, then each completed line with two latencies:
- first partial: from the start of the line to the first text on screen;
- finalization: Moonshine's last_transcription_latency_ms.
Press Ctrl+C to stop.
"""

import argparse
import csv
import time
from statistics import median

from moonshine_voice import Error, LineCompleted, LineTextChanged, MicTranscriber, ModelArch

OUTPUT_CSV = "edge_latency.csv"


class LatencyLogger:
    """Listens to Moonshine events and records the latencies of each line."""

    def __init__(self):
        self.stream_start = None  # set as soon as the microphone starts
        self.first_partial_ms = {}  # line id -> ms
        self.rows = []

    def __call__(self, event):
        if isinstance(event, LineTextChanged):
            self.on_text(event.line)
        elif isinstance(event, LineCompleted):
            self.on_line(event.line)
        elif isinstance(event, Error):
            print(f"\nMoonshine error: {event.error}")

    def on_text(self, line):
        if line.text.strip() and line.line_id not in self.first_partial_ms:
            # line.start_time is in seconds from the start of the audio stream.
            spoken_at = self.stream_start + line.start_time
            self.first_partial_ms[line.line_id] = (time.monotonic() - spoken_at) * 1000
        print(f"\r\033[K{line.text}", end="", flush=True)

    def on_line(self, line):
        if not line.text.strip():
            return
        partial = self.first_partial_ms.get(line.line_id)
        final = line.last_transcription_latency_ms
        shown = "n/a" if partial is None else f"{partial:.0f} ms"
        print(f"\r\033[K{line.text}\n  first partial: {shown}, finalization: {final} ms")
        self.rows.append([line.text, round(line.duration, 2),
                          "" if partial is None else round(partial), final])


def main():
    parser = argparse.ArgumentParser(description="Edge ASR with Moonshine.")
    parser.add_argument("--device", type=int, default=None, help="microphone index (default: system microphone)")
    args = parser.parse_args()

    logger = LatencyLogger()
    mic = MicTranscriber().language("en").model_arch(ModelArch.TINY_STREAMING).device(args.device)
    mic.add_listener(logger)
    mic.load()  # downloads the model the first time

    with mic:
        mic.start()
        logger.stream_start = time.monotonic()  # audio is accepted once start() returns
        print("Listening. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            mic.stop()  # completes the line in progress

    if logger.rows:
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["text", "audio_s", "first_partial_ms", "finalization_ms"], *logger.rows])
        print(f"\n{len(logger.rows)} lines, median finalization "
              f"{median(r[3] for r in logger.rows):.0f} ms -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
