# Speech recognition: cloud vs. edge

Two ways to turn a spoken command into text, with the latency of each one.

| Script | What it does |
|---|---|
| `record_audio.py` | Saves one-second WAV files, to check the microphone |
| `cloud_asr.py` | Sends audio to a Whisper server and logs the round-trip time |
| `moonshine_asr.py` | Transcribes on the Raspberry Pi and logs first-partial and finalization latency |

## Run

Find the index of the USB microphone, then use it in place of 1:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"

python record_audio.py --device 1
python cloud_asr.py --device 1 --url https://<server-address>/predict --seconds 3
python moonshine_asr.py --device 1
```

The cloud client works with the LitServe server from the
[course page](https://valentinopeluso.github.io/ECAI27/labs/3-asr.html). In `4.2-tts_api.py`, set
`skip_special_tokens=True`, or Whisper's control tokens end up in the transcript.

## Design notes

- **The audio callback never waits for the network.** It only puts audio in a queue, and a second thread
  sends it. With the request inside the callback, a slow server would make the microphone lose audio.
- **Block length is a trade-off.** One-second blocks answer sooner but cut words in half.
- **The latencies measure different things.** The cloud round trip starts only after a whole block has
  been recorded. Moonshine shows partial text while the user is still speaking.

## Results

Not measured yet.

| | Cloud, 1 s blocks | Cloud, 3 s blocks | Moonshine |
|---|---:|---:|---:|
| Median round trip (ms) | | | n/a |
| Median first partial text (ms) | n/a | n/a | |
| Median finalization (ms) | n/a | n/a | |
