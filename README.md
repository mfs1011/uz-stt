# uz-stt

Local Uzbek speech-to-text server built on [tinyasr](https://github.com/dkaraush/tinyasr), the on-device speech
library behind Telegram's new voice dictation. Runs on CPU only, no GPU and no external API.

How it works, and what each library and model does here, in Uzbek: [QANDAY_ISHLAYDI.md](QANDAY_ISHLAYDI.md).

## Run

Needs Rust 1.85 or newer and `ffmpeg` on `PATH`. The speech-to-text models are in the repo (`models/`, 36 MB).
Tested on macOS (Apple M4, CPU only). Step-by-step setup for macOS, Linux and Windows, including installing Rust,
in Uzbek: [ORNATISH.md](ORNATISH.md).

```bash
git clone https://github.com/mfs1011/uz-stt.git && cd uz-stt
cargo build --release
./target/release/uz-stt            # http://127.0.0.1:8080
```

Open http://127.0.0.1:8080. "Real vaqtda" shows the text while you speak. Below it you can record a clip or upload a
file.

To open it from other computers on the network: `HOST=0.0.0.0 ./target/release/uz-stt`, then `http://<this machine's
IP>:8080`. File upload works there. The microphone (live text and recording) does not: browsers allow it only on
`localhost` or over HTTPS, so put the server behind an HTTPS proxy for that. The diarizer stays on `127.0.0.1`.

| Env | Default | |
|---|---|---|
| `PORT` / `HOST` | `8080` / `127.0.0.1` | |
| `THREADS` | `4` | threads per transcription |
| `CONCURRENCY` | `1` | file transcriptions at the same time |
| `MAX_STREAMS` | `4` | live WebSocket streams at the same time |
| `MODELS_DIR` | `models` | holds `uz.tzf.gz` and `silero_vad.onnx.gz` |
| `DIARIZER_URL` | `http://127.0.0.1:8081` | the diarizer sidecar, for `?diarize=1` |

### Who said what: the diarizer

Splitting a call between the people in it ("Gapiruvchilarni ajratish" on the test page, `?diarize=1` in the API)
needs a second process, a Python sidecar. Without it plain transcription still works, and those requests fail with
503. It needs Python 3.12, [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`) and about 3 GB
of disk: 1.5 GB of Python packages (torch, NeMo), 110 MB of ONNX models, and 1.2 GB of NVIDIA models that it
downloads from Hugging Face on first start (public, no token needed).

```bash
uv venv --python 3.12 diarizer/.venv
uv pip install --python diarizer/.venv/bin/python -r diarizer/requirements.txt
diarizer/fetch_models.sh                           # pyannote segmentation-3.0 + TitaNet-large
diarizer/.venv/bin/python diarizer/service.py      # http://127.0.0.1:8081, prints "diarizer ready" when loaded
```

On Linux, ask for the CPU build of torch, or the CUDA one comes in (several GB more):

```bash
uv pip install --python diarizer/.venv/bin/python -r diarizer/requirements.txt "torch==2.15.0+cpu" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

On Windows, run both parts in WSL2: NeMo does not support Windows itself. The server alone (no diarization) has no
Unix-only code and should build natively with the MSVC toolchain, but that is untested. Linux and Windows are
untested in general.

Run it in a second terminal, before or after the server. To have a recorded IVR robot named in the transcript, add
a sample of its voice (see "Known voices" below).

## API

```bash
curl -X POST --data-binary @voice.ogg "http://127.0.0.1:8080/api/transcribe?lang=uz-Latn&beam=4"
```

- Body: the raw audio file (ogg/opus from Telegram, mp3, m4a, webm, wav: anything ffmpeg reads). Max 50 MB.
- `lang`: `uz-Latn` (default), `uz-Cyrl`, `uz-Latin-Russian`, `en`.
- `beam`: `1` is fastest, `4` (default) is most accurate.

```json
{
  "text": "Olimpiada o'yinlarining oltin medali ...",
  "words": [{ "text": "Olimpiada", "start": 1.12, "end": 1.76 }],
  "language": "uz-Latn",
  "duration_sec": 23.64,
  "processing_sec": 0.62,
  "rtf": 0.026
}
```

`GET /health` returns the model's languages.

### Who said what (diarization)

`?diarize=1` asks the diarizer sidecar who speaks when, and splits the words between the speakers. `&speakers=N`
gives the number of people when it is known (known voices such as the robot included); leave it out to let the
sidecar count them. People are numbered in the order they first speak; known voices come last and carry a `name`.

```json
{
  "text": "...",
  "speakers": 4,
  "utterances": [
    { "speaker": 4, "name": "Robot", "start": 0.3, "end": 3.4, "text": "Assalomu alaykum. ... xush kelibsiz.", "word_range": [0, 6] },
    { "speaker": 1, "start": 5.6, "end": 10.8, "text": "Assalomu alaykum, ... operator, eshitaman ...", "word_range": [6, 22] },
    { "speaker": 2, "start": 11.6, "end": 13.8, "text": "Assalomu alaykum. O'zim ham telefon qiluvdim.", "word_range": [22, 28] }
  ],
  "diarization": { "method": "counts nemotron=4, nemotron-stream=4, sortformer=2 -> 4; sherpa-titanet split + per-segment recluster + known voices: Robot", "speakers_found": 4, "seconds": 160.2 }
}
```

`word_range` is `[first, last + 1)` in `words`: the utterance's words with their times. An utterance ends where the
speaker changes and after a pause of over 2 s.

`speech` lists when each person's voice is heard, from the diarizer, numbered like `speaker` in `utterances`. Two
people's spans can cover the same moment: that is where they talk at once. In a mono call only one of them gets the
words there (one transcript per channel), so `speech` is the place to see the overlap.

```json
"speech": [{ "speaker": 2, "start": 169.0, "end": 172.4 }, { "speaker": 3, "start": 168.2, "end": 170.6 }]
```

`speakers_info` describes each person: `name` for a known voice, and `pitch_hz` with `gender` (`male` under 170 Hz,
else `female`) when there was enough voiced speech. On two real calls the men measured 130 and 157 Hz, the women
186-262 Hz. It is an estimate from the voice, not a fact about the person.

```json
"speakers_info": [{ "speaker": 1, "name": null, "channel": null, "pitch_hz": 186.0, "gender": "female" }]
```

#### Stereo calls

A call recorder can write the two sides of a call on two channels (Asterisk `MixMonitor` with the `D` option,
FreeSWITCH `RECORD_STEREO=true`). The server checks every upload: when the left channel is much louder than the right
in some stretches and much quieter in others (the 10th and 90th percentiles of the level difference over 12 dB apart),
the channels are two sides. Then:

- each channel is transcribed on its own, so two people talking at once are both transcribed;
- a word on one channel is dropped when the other channel is over 6 dB louder at that moment (the other side
  leaking in);
- with `diarize=1` each channel is diarized on its own (the robot and the operators on the agent's side, say), and
  `speakers` is ignored;
- utterances and words carry `"channel": 0 | 1`, the answer has `"channels": 2`, and `words` lists channel 0's words,
  then channel 1's.

Any other upload, including a mono call copied to two channels, is mixed to mono.

#### Turn boundaries

The diarizer's boundary between two people is often half a second early or late, which puts a word or two on the
wrong side. Where a boundary falls in the middle of a sentence, the server moves it to the best pause within 4 words
(2.5 s): the longest gap, with 0.3 s extra after a sentence end, when that beats the current place by 0.3 s
(`snap_to_sentences` in `src/lib.rs`). On two real calls this fixed 7 words and broke none. On the synthetic benchmark
it costs 0.4% of words (99.17% -> 98.79% right), because its conversations are cut from read sentences and often
change speaker in the middle of one, which real talk rarely does.

Transcription and diarization run at the same time. Each word goes to the speaker whose segment covers the middle of
the word. If the sidecar is not running, the request fails with 503 and says how to start it.

The sidecar is `diarizer/service.py`, on port 8081. It runs the most accurate setup in
`diarization-bench/RESULTS.md` ("count-max"):

1. Three models count the speakers: Nemotron-3-Diarization offline, Nemotron-3-Diarization streaming and Sortformer
   v2.1. The largest count wins, and a "speaker" with under 1 s of speech is not counted.
2. sherpa-onnx (pyannote segmentation-3.0 + TitaNet-large) splits the audio between exactly that many speakers.
3. Known voices: a segment that sounds like a sample in `diarizer/voices/` gets that sample's name (see below).
4. Every other segment is embedded on its own with TitaNet and the segments are clustered again. sherpa-onnx embeds
   each speaker of a 10 s window as its segmentation model sees them, and that model can take two similar voices in
   one window for one person (a female IVR robot right before a female operator). Re-clustering per segment splits
   them. On the benchmark it cut wrong-speaker errors from 2.0% to 0.7% (`diarization-bench/scripts/recluster.py`).
5. Overlap: sherpa-onnx gives each moment to one person. Where the Nemotron streaming model from step 1 hears two
   people at once, both are marked as talking (known voices excepted). On the benchmark this finds 34.8% of the
   overlapped speech instead of 27.9%, and 97.5% of what it marks is right. It runs only when `speakers` is not
   given.

#### Known voices

A voice that is the same in every call, such as the IVR robot, is found by comparing with a sample rather than left
to clustering. Put a few seconds of that voice alone in `diarizer/voices/<Name>.wav` (16 kHz mono; `<Name>.2.wav` for
a second sample) and restart the diarizer:

```bash
ffmpeg -i call.mp3 -ss 0.1 -to 3.5 -ac 1 -ar 16000 diarizer/voices/Robot.wav
```

A segment of at least 0.8 s whose TitaNet similarity to a sample is at least `KNOWN_SIM` (0.7) gets that name. Its
utterances carry `"name": "Robot"`, and the count of the other speakers drops by one. The robot greeting of two
different calls scored 0.93 against each other; the operators scored 0.35-0.45 against it. No sample is shipped:
they are cut from real calls, so `diarizer/voices/*.wav` stays out of git.

Setting up and starting the diarizer: "Who said what: the diarizer" under Run.

On 4 CPU threads (M4) a 61 s conversation takes about 39 s to split, or about 8 s with `&speakers=N`. The
transcription takes about 2 s. The 8080 server waits up to one hour for the diarizer.

### Long files: jobs with progress

`POST /api/jobs` takes the same body and query as `/api/transcribe`, starts the work and returns at once:

```bash
curl -X POST --data-binary @call.ogg "http://127.0.0.1:8080/api/jobs?diarize=1"   # {"id":"1a23b31ecfd1"}
curl http://127.0.0.1:8080/api/jobs/1a23b31ecfd1
```

```json
{
  "status": "running",
  "stage": "transcribe",
  "asr_progress": 1.0,
  "duration_sec": 61.4,
  "elapsed_sec": 49.7,
  "diarize_progress": { "stage": "count-sortformer", "progress": 0.71, "speakers": null, "elapsed": 49.6 }
}
```

- `status`: `running`, `done` or `error`. When `done`, `result` holds the same JSON as `/api/transcribe`; when
  `error`, `error` says why.
- `stage`: `queued`, `decode`, `transcribe`, `done`. `asr_progress` runs from 0 to 1. `text` appears as soon as the
  transcription is done, while the speakers are still being worked out.
- `CONCURRENCY` limits decoding and transcription only. Diarization waits in the sidecar's own queue (one at a time),
  so a long diarization does not hold back the next file's text.
- `diarize_progress` (with `diarize=1`, while running) comes from the sidecar's `GET /progress?job=<id>`. Its stages
  are `count-nemotron`, `count-stream`, `count-sortformer`, then `split`; with `speakers=N` only `split`.
  `speakers` is filled in once the count is known.
- Jobs are kept for one hour. The test page uses this API and polls every 0.7 s.

When the result is in, the test page shows:

- a player with a timeline: one lane per person (and per channel for a stereo call) drawn from the diarizer's voice
  spans, so two lanes can be lit at the same moment, plus an orange "Ustma-ust" lane for where people talk at once; a
  playhead, zoom, speed (0.75-2x), previous/next utterance (also the arrow keys; space plays and pauses);
- a card per person: speaking time and share, words, words per minute, turns, and the voice estimate;
- the transcript, each word lighting up as it is spoken (synced on every animation frame).

Clicking a block or a word plays from there. Clicking a person's card or lane name plays only that person's
utterances, skipping the others.

### Live text (WebSocket)

`GET /ws/stream?lang=uz-Latn&beam=4` upgrades to a WebSocket. Send binary frames of 16 kHz mono `f32` little-endian
PCM as the audio arrives (the test page sends 100 ms frames), then the text `stop`. The server answers with JSON:

```json
{"type":"partial","open":"Olimpiada o'yinlarining oltin medali","tail":"sovrindori"}
{"type":"commit","text":"Olimpiada o'yinlarining ... kerak edi.","words":[{"text":"Olimpiada","start":1.12,"end":1.76}]}
{"type":"done"}
```

- `partial` replaces the previous partial. `open` is fairly sure; `tail` is the newest guess.
- `commit` text is final, and comes after all earlier commits.
- `done` means everything is final; the server then closes the socket.

At most `MAX_STREAMS` (4) streams run at once. A stream stops by itself after 15 minutes of audio.

`scripts/live_client.py` streams a file at real-time pace and prints the events (`pip install websockets`):

```bash
python scripts/live_client.py samples/fleurs-uz/10085397880080377835.wav
```

On the 23.6 s clip, M4, 4 threads: the first words appeared 1.9 s after the stream started (speech begins at about
1.1 s). The text then ran about 0.3-0.5 s behind the audio. The final text came 0.6 s after the audio ended, and was
the same as in file mode. With 4 streams at once, the final text came 0.7-1.5 s after the end.

## Benchmark

```bash
./target/release/bench samples/fleurs-uz 4      # LANGS=uz-Latn THREADS=4 by default
```

12 clips from the FLEURS Uzbek dev set (117 s of read speech), Apple M4, 4 threads:

| beam | WER | speed |
|---|---|---|
| 4 | 12.9 % | 33x real time |
| 1 | 13.9 % | 44x real time |

4 of the 25 errors at beam 4 come from formatting, not recognition: the model writes digits ("18 ta") where FLEURS
spells the numbers out ("o'n sakkizta"). Read speech is the easy case. Real Telegram voice messages, with noise,
dialects and Russian words, still need to be measured.

## Notes

- The model writes Uzbek Latin compactly (`ş ç ö ğ`). `to_standard_latin` in `src/lib.rs` turns that into
  `sh ch o' g'`.
- Pass the model's own language codes. `uz` matches none of them, and tinyasr then tries every language on each
  piece: it is about 4x slower and mixes Cyrillic into the output.

## License

GPL-3.0-or-later, the same as tinyasr. `vendor/tinyasr` is an unmodified copy of upstream commit
`5144cc9dc6251fc6f451d59f3431e1664ab07fc3` (see `vendor/tinyasr/UPSTREAM_COMMIT`); `models/` holds that commit's
`uz.tzf.gz` and `silero_vad.onnx.gz`. The models were trained mainly on YODAS v3 (ESPnet, CC BY 3.0). The Uzbek model
was trained with kotib.ai. Silero VAD is MIT. The `samples/fleurs-uz` clips come from Google FLEURS (CC BY 4.0).

`diarizer/fetch_models.sh` downloads pyannote segmentation-3.0 as ONNX (MIT, its `LICENSE` beside it) and NVIDIA
TitaNet-large as ONNX (CC BY 4.0), both from the sherpa-onnx project (Apache-2.0). Nemotron-3-Diarization (OpenMDW-1.1) is
downloaded from Hugging Face.

Running this as a network service does not require publishing your source. Distributing a binary or an app that
contains it does (GPL-3.0).
