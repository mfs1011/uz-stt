# Speaker diarization for Uzbek: benchmark

Who spoke when, tested on CPU (Apple M4, 4 threads), 2026-12-03. The goal is to pick what to add to `uz-stt`, so
each transcript says which person said each sentence.

## Result

| System | DER | Wrong speaker | Speakers counted right | Speed (clean CPU) | Needs speaker count | License |
|---|---|---|---|---|---|---|
| **Count-max + per-segment re-clustering (what `uz-stt` runs)** | **10.6%** | **0.7%** | **20/20** | ~1.5x | no | as below |
| Count-max: 3 models count, the largest count wins, sherpa-onnx + TitaNet splits | **11.9%** | **2.0%** | **20/20** | ~1.6x | no | OpenMDW-1.1 + NVIDIA Open Model License + Apache-2.0 + CC-BY-4.0 |
| sherpa-onnx + TitaNet, true count given | **11.9%** | **2.0%** | 20/20 | 8.7x real time | **yes** | Apache-2.0 + CC-BY-4.0 |
| sherpa-onnx + ERes2Net-large, true count given | 12.4% | 2.5% | 20/20 | ~2x* | yes | Apache-2.0 |
| Hybrid: Nemotron counts, sherpa-onnx + TitaNet splits | 13.5% | 3.7% | 18/20 | ~7x | no | OpenMDW-1.1 + Apache-2.0 + CC-BY-4.0 |
| **Nemotron-3-Diarization, offline** | 16.1% | 5.7% | 18/20 | **45x** | no | OpenMDW-1.1 |
| Sortformer 4spk v2.1, offline | 17.6% | 5.1% | 17/20 | ~11x* | no | NVIDIA Open Model License |
| **Nemotron-3-Diarization, live (1.04 s latency)** | 17.9% | 6.6% | 19/20 | **2.5x** | no | OpenMDW-1.1 |
| sherpa-onnx + ERes2NetV2, threshold 0.5 | 18.6% | 8.7% | 11/20 | ~2x* | no | Apache-2.0 |
| Count by silhouette: candidate counts checked by TitaNet embeddings | 16.7% | 6.8% | 16/20 | ~2x* | no | |
| sherpa-onnx + TitaNet, threshold 0.4 | 30.9% | 21.0% | 1/20 | ~4x* | no | Apache-2.0 + CC-BY-4.0 |
| sherpa-onnx + WeSpeaker ResNet293, true count (first 2 files only, then stopped: slow) | 21.3% | 13.2% | 2/2 | <1x | yes | CC-BY-4.0 |

*Measured while other benchmarks shared the CPU. The other speeds come from a clean run on 3 conversations (229 s).

- **DER** (diarization error rate) is missed speech, plus false alarms, plus speech given to the wrong speaker. It is
  scored with a 0.25 s collar, overlapping speech included.
- **Wrong speaker** is only the last part: speech the system heard but gave to the wrong person. For "who said what",
  this is the number that matters.
- About 9 points of every DER come from the reference, not from the systems. Each reference turn is one segment, so
  the pauses inside a turn count as speech. This penalty is the same for every system.

The full table, with DER for each kind of conversation, is in `results/table.md`.

### By conversation type (DER %)

| | 2 spk, M+F | 2 spk, F+F | 3 spk | 3 spk, overlap | 3 spk, Telegram-like | 4 spk | 6 spk |
|---|---|---|---|---|---|---|---|
| Hybrid | 9.4 | 14.6 | 9.3 | 14.1 | 10.6 | 16.3 | 27.1 |
| Nemotron offline | 9.6 | 13.1 | 14.9 | 10.8 | 15.5 | 21.8 | 37.8 |
| Nemotron live | 10.8 | 17.7 | 23.1 | 10.8 | 16.8 | 24.6 | 25.1 |
| Sortformer v2.1 | 13.6 | 12.5 | 11.7 | 14.8 | 32.0 | 11.9 | 36.7 |

## Recommendation

0. **Most accurate, when time does not matter: count-max** (`scripts/smart_count.py`; this is what
   `uz-stt/diarizer/service.py` runs now).
   - Each model sometimes misses a person (Nemotron offline: 3 for 4 and 5 for 6), but never in the same file. So
     three models count: Nemotron-3 offline, Nemotron-3 streaming and Sortformer v2.1. The largest count wins, and a
     "speaker" with under 1 s of speech is not counted.
   - sherpa-onnx + TitaNet then splits the audio between that many speakers.
   - It found the right number of people in 20 of 20 files. Its result is identical to being told the true count:
     2.0% wrong-speaker errors.
   - Speed, clean CPU: a 61 s conversation takes about 39 s, or about 8 s when the count is given.
   - Checking candidate counts with embedding silhouette was worse: it picked too many people in 4 files.
   - Bigger embedding models did not beat TitaNet: ERes2Net-large reached 2.5%, and ResNet293 was worse and very
     slow.
1. **Uploaded files, faster: the hybrid.**
   - Nemotron-3-Diarization finds how many people speak.
   - sherpa-onnx with TitaNet then splits the audio between that many speakers.
   - Without being told the count, it gives speech to the wrong person 3.7% of the time, and runs about 7x faster
     than real time on 4 CPU threads.
   - If speed matters more than accuracy, Nemotron alone runs at 45x real time with 5.7% wrong-speaker errors.
2. **When the count is known, pass it.** A phone call has 2 speakers. With the count given, sherpa-onnx with
   TitaNet gives speech to the wrong person only 2.0% of the time.
3. **Live: Nemotron-3-Diarization in streaming mode.** At 1.04 s latency it gives speech to the wrong person 6.6% of
   the time, and runs at 2.5x real time on 4 threads: about 2 live streams per 4 cores. More streams need a GPU, or
   the model's native C++ runtime (NeMo-Speech.cpp with the GGUF file), which was not tested here.
4. **Weak spots:** 5-6 speakers in one recording (DER 25-38% for every system), and two women with similar voices.
   sherpa-onnx left to guess the number of speakers on its own (threshold modes) is unusable: it counts right in 1-11
   of 20 files.

5. **Re-cluster per segment** (`scripts/recluster.py`, added after the first real call recordings).
   - In a real call, a female IVR robot greets the caller and a female operator answers 2 s later. sherpa-onnx put
     both in one cluster, although their TitaNet similarity is only 0.32-0.45. The cause: sherpa-onnx embeds each
     *local* speaker of a 10 s window, and its segmentation model took the two voices in that window for one person.
   - Fix: embed every final segment on its own (segments of 1.5 s or more), cluster them again into the same count
     (average linkage, cosine, then duration-weighted centroid refinement). A shorter segment goes to the nearest
     centroid, or, if it overlaps another segment, to the new speaker of its old label, never the overlapped one's.
   - Benchmark: wrong-speaker errors 2.0% -> 0.7%, DER 11.9% -> 10.6%, no category worse. On the first real call it
     separated the robot and put the caller's last words, which sherpa-onnx had made a "4th person", back with him.
   - A voice that is identical in every call (the robot: 0.93 between two calls) is safer matched against a stored
     sample than clustered; `uz-stt` does both.

6. **Turn boundaries snapped to pauses** (`snap_to_sentences` in `uz-stt/src/lib.rs`). A boundary in the middle of a
   sentence moves to the best pause within 4 words: the longest gap, plus 0.3 s after a sentence end, when it beats
   the current place by 0.3 s.
   - Real calls: fixed 7 words, broke none (for example, the start of an operator's question that had gone to the
     caller now goes to the operator who asked it). The rule was tuned on these two calls, so it needs checking on
     more.
   - Word-level who-said-it on the 19 synthetic conversations (count given): 99.17% -> 98.79%. The 7 words it loses
     are all where the synthetic reference changes speaker in the middle of a sentence ("...joyi | g'arbliklar..."),
     because the conversations are cut from read sentences at pauses. Real conversation rarely does that.
7. **Overlap from the streaming model** (`add_overlaps` in `uz-stt/diarizer/service.py`, `scripts/overlap_union.py`
   logic). sherpa-onnx gives each moment to one speaker at most, so where two people talk at once it hears one of
   them. Count-max already runs Nemotron streaming, which does mark two speakers at once. Each of its speakers is
   mapped to ours by the time both systems hear that person alone (over half of it), and where it hears two or more,
   the mapped speakers are marked as talking too.
   - On the 19 synthetic conversations: overlap found 27.9% -> 34.8% of the reference overlap, and 97.5% of what it
     marks as overlap is overlap. DER 10.6% -> 10.4%. No system here finds more than about a third of the overlap.
     The synthetic overlap is mixed in at low level, so this is a lower bound.
   - Known voices get no overlap added: a recorded prompt does not talk over people, and on a real call the mapping
     put the robot into the operator's overlaps.
   - Runs only when the count is not given (the streaming model only runs then).

### How it fits into `uz-stt`

tinyasr already returns a time for every word. Diarization returns `(start, end, speaker)` segments. Each word goes
to the speaker whose segment covers the middle of the word.

- sherpa-onnx has an official Rust crate, so it can run inside the Rust server.
- Nemotron runs in Python (Transformers) today. Two options: a small Python sidecar service, or the C++ runtime.

## Test set

- **19 synthetic Uzbek conversations, 18 min**, built from Google FLEURS `uz_uz` read speech:
  - 2, 3, 4 and 6 speakers, with 1-6 turns per speaker;
  - 3 conversations with overlapping speech;
  - 3 conversations made to sound like Telegram voice messages: noise at 15 dB SNR, then Opus at 16 kbit/s.
  - Built by `scripts/make_convs.py`; the reference is exact because the conversations were assembled.
- **1 real English conversation**: pyannote's 30 s two-speaker `sample.wav`, with its RTTM.
- FLEURS has no speaker ids, and recordings of the same sentence are often by the same person. Measured by
  `scripts/check_speakers.py`: the median similarity of such pairs is 0.67, the same range as two halves of one
  clip.
- Speaker ids were therefore assigned by clustering speaker embeddings from two models
  (`scripts/speaker_ids.py`). The two models agreed on 99.7% of clip pairs. The result is 3 female speakers (dev
  split) and 3 male speakers (train split).

### Limits of this test

- Read speech, not real conversations. Real calls have crosstalk, interruptions and phone-line audio. The ranking
  should be checked on 5-10 real Uzbek recordings with hand-made labels before choosing for production.
- Only 6 distinct people in total, and each male speaker has only 3 clips, so these clips repeat across
  conversations.
- The sherpa-onnx thresholds were only tried at 0.4 and 0.5, on the same data.
- Not tested:
  - pyannote `speaker-diarization-community-1` (gated: it needs a Hugging Face token; `scripts/run_pyannote.py` is
    ready);
  - paid APIs (AssemblyAI, ElevenLabs Scribe, pyannoteAI);
  - DiariZen (its CC-BY-NC license rules out commercial use).

## Reproduce

```bash
python3 -m venv .tools && .tools/bin/pip install uv
.tools/bin/uv venv --python 3.12 .venv && .tools/bin/uv pip install --python .venv/bin/python sherpa-onnx pyannote.metrics numpy soundfile scipy
.tools/bin/uv venv --python 3.12 .venv-nemo && .tools/bin/uv pip install --python .venv-nemo/bin/python "nemo_toolkit[asr]" soundfile
# data: FLEURS uz_uz dev (all) + 12 MALE train clips into data/fleurs, pyannote sample into data/pyannote
.venv/bin/python scripts/speaker_ids.py models/nemo_en_titanet_large.onnx models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx
.venv/bin/python scripts/make_convs.py data/fleurs data/convs
.venv-nemo/bin/python scripts/run_nemotron_hf.py results offline           # and low_latency
.venv-nemo/bin/python scripts/run_nemo.py nvidia/diar_streaming_sortformer_4spk-v2.1 results offline
.venv/bin/python scripts/run_sherpa.py models/nemo_en_titanet_large.onnx results oracle count:Nemotron-3-Diarization-offline
.venv/bin/python scripts/evaluate.py results --md results/table.md
.venv/bin/python scripts/speed.py sherpa && .venv-nemo/bin/python scripts/speed.py nemotron
```

Models: sherpa-onnx segmentation (pyannote segmentation-3.0, MIT) and the speaker embedding models, mirrored at
`huggingface.co/csukuangfj/speaker-embedding-models`. The NVIDIA models are downloaded by their scripts. On a slow
PyPI connection, `--index-url https://mirrors.aliyun.com/pypi/simple/` helps. NeMo 3.0.0 cannot load
Nemotron-3-Diarization (its RoPE attention is not supported), so that model runs through Transformers.
