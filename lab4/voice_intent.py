"""Lab 4, exercise 3: microphone -> Moonshine -> intent classifier -> device action.

    python voice_intent.py              on the Raspberry Pi
    python voice_intent.py --laptop     type commands, simulated sensor, no upload

Uploading uses the Redis database of Lab 2. Set these before starting:
    export REDIS_HOST=... REDIS_PORT=... REDIS_PASSWORD=...
Press Ctrl+C to stop.
"""

import argparse
import os
import random
import threading
import time
import uuid

from intent_classifier import IntentClassifier

# The lab does not give these values. They are the ones Homework 2 uses.
MIN_INTERVAL = 1.0
MAX_INTERVAL = 5.0
STEP = 1.0


class Monitor:
    """Device settings. Only the command thread changes them; the sensor loop only reads."""

    def __init__(self):
        self.cloud_enabled = True
        self.interval = 2.0  # seconds between measurements

    def apply(self, intent):
        """Carry out the action for an intent and return a message."""
        if intent == "enable_cloud":
            self.cloud_enabled = True
            return "Cloud transmission is on."
        if intent == "disable_cloud":
            self.cloud_enabled = False
            return "Cloud transmission is off."
        if intent == "increase_interval":
            if self.interval >= MAX_INTERVAL:
                return f"Interval already at the maximum ({MAX_INTERVAL:.0f} s)."
            self.interval = min(MAX_INTERVAL, self.interval + STEP)
            return f"Interval increased to {self.interval:.0f} s."
        if intent == "decrease_interval":
            if self.interval <= MIN_INTERVAL:
                return f"Interval already at the minimum ({MIN_INTERVAL:.0f} s)."
            self.interval = max(MIN_INTERVAL, self.interval - STEP)
            return f"Interval decreased to {self.interval:.0f} s."
        return "No action."


def handle_command(text, classifier, monitor):
    text = text.strip()
    if not text:
        return
    intent, confidence = classifier.predict(text)
    print(f"\n  Heard:  {text}\n  Intent: {intent} ({confidence:.1%})\n  Action: {monitor.apply(intent)}\n")


# --- Real devices (Raspberry Pi) ---------------------------------------------

def open_microphone(on_text, device):
    from moonshine_voice import MicTranscriber, ModelArch

    mic = MicTranscriber().language("en").model_arch(ModelArch.TINY_STREAMING).device(device)
    mic.on_line(lambda line: on_text(line.text))
    mic.on_error(lambda err: print(f"Speech recognition error: {err}"))
    mic.load()
    mic.start()
    return mic


class DHT11:
    def __init__(self):
        import adafruit_dht
        from board import D4

        self._open = lambda: adafruit_dht.DHT11(D4)
        self._sensor = self._open()

    def read(self):
        """Return (temperature, humidity), or None: failed reads are common on the DHT-11."""
        try:
            temperature, humidity = self._sensor.temperature, self._sensor.humidity
        except Exception as err:
            print(f"Sensor read failed: {err}")
            self._sensor.exit()
            self._sensor = self._open()
            return None
        return None if temperature is None or humidity is None else (temperature, humidity)


class RedisUploader:
    def __init__(self):
        import redis

        self._error = redis.RedisError
        self._client = redis.Redis(
            host=os.environ["REDIS_HOST"],
            port=int(os.environ["REDIS_PORT"]),
            username=os.environ.get("REDIS_USERNAME", "default"),
            password=os.environ["REDIS_PASSWORD"],
            socket_timeout=5,
        )
        self._client.ping()  # fail at startup, not at the first sample
        self._mac = ":".join(f"{byte:02x}" for byte in uuid.getnode().to_bytes(6, "big"))

    def send(self, temperature, humidity):
        now_ms = int(time.time() * 1000)
        try:
            self._client.ts().add(f"{self._mac}:temperature", now_ms, temperature)
            self._client.ts().add(f"{self._mac}:humidity", now_ms, humidity)
            return "sent to Redis"
        except self._error as err:
            return f"upload failed: {err}"


# --- Stand-ins for --laptop --------------------------------------------------

def open_keyboard(on_text):
    def read_lines():
        while True:
            try:
                on_text(input())
            except EOFError:
                return

    threading.Thread(target=read_lines, daemon=True).start()


class FakeSensor:
    def read(self):
        return random.randint(19, 23), random.randint(40, 50)


class NoUploader:
    def send(self, temperature, humidity):
        return "would be sent (laptop mode)"


# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Voice-controlled temperature and humidity monitor.")
    parser.add_argument("--model-dir", default="results")
    parser.add_argument("--device", type=int, default=None, help="microphone index (default: system microphone)")
    parser.add_argument("--laptop", action="store_true", help="typed commands, simulated sensor, no upload")
    args = parser.parse_args()

    if not args.laptop:
        missing = [v for v in ("REDIS_HOST", "REDIS_PORT", "REDIS_PASSWORD") if v not in os.environ]
        if missing:
            parser.error(f"set {', '.join(missing)} first, or use --laptop")

    monitor = Monitor()
    classifier = IntentClassifier(args.model_dir)
    sensor, uploader = (FakeSensor(), NoUploader()) if args.laptop else (DHT11(), RedisUploader())

    def on_text(text):
        handle_command(text, classifier, monitor)

    mic = open_keyboard(on_text) if args.laptop else open_microphone(on_text, args.device)
    print("Type a command and press Enter." if args.laptop else "Listening.", "Ctrl+C to stop.")

    try:
        while True:
            reading = sensor.read()
            if reading:
                destination = uploader.send(*reading) if monitor.cloud_enabled else "local only"
                print(f"{time.strftime('%H:%M:%S')}  {reading[0]} °C  {reading[1]} %  "
                      f"every {monitor.interval:.0f} s  [{destination}]")
            time.sleep(monitor.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if mic:
            mic.close()


if __name__ == "__main__":
    main()
