"""Run nvidia/Nemotron-3-Diarization through Transformers over the test set, offline or streaming.

usage: run_nemotron_hf.py <out_root> <offline|low_latency|very_low_latency|ultra_low_latency>
Writes <out_root>/Nemotron-3-Diarization-<mode>/<uri>.rttm and timing.json. CPU.
"""

import glob
import json
import os
import sys
import time

import soundfile as sf
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MID = "nvidia/Nemotron-3-Diarization"


def offline(model, proc, audio):
    inputs = proc(audio, sampling_rate=16000)
    with torch.inference_mode():
        logits = model(**inputs).logits
    return proc.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]


def streaming(model, proc, audio):
    """The model card's chunk loop: what a live microphone session would see."""

    def chunks():
        yield proc(audio[: proc.num_samples_first_audio_chunk], sampling_rate=16000, is_streaming=True, is_first_audio_chunk=True)
        mel = proc.num_mel_frames_per_step
        start = proc.audio_chunk_start(mel)
        while (end := start + proc.num_samples_per_audio_chunk) <= audio.shape[0]:
            yield proc(audio[start:end], sampling_rate=16000, is_streaming=True, is_first_audio_chunk=False)
            mel += proc.num_mel_frames_per_step
            start = proc.audio_chunk_start(mel)
        yield proc(audio[start:], sampling_rate=16000, is_streaming=True, is_first_audio_chunk=False, is_last_audio_chunk=True)

    cache, logits = None, []
    with torch.inference_mode():
        for inputs in chunks():
            out = model(**inputs, speaker_cache=cache)
            logits.append(out.logits)
            cache = out.speaker_cache
    return proc.extract_speaker_dict(torch.cat(logits, dim=1))[0]


def main():
    out_root, mode = sys.argv[1], sys.argv[2]
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    proc = AutoProcessor.from_pretrained(MID)
    model = AutoModelForAudioFrameClassification.from_pretrained(MID).eval()
    run = offline
    if mode != "offline":
        proc.set_streaming_mode(mode)
        run = streaming
    files = sorted(glob.glob(os.path.join(ROOT, "data/convs/*.wav"))) + [os.path.join(ROOT, "data/pyannote/sample.wav")]
    d = os.path.join(out_root, f"Nemotron-3-Diarization-{mode}")
    os.makedirs(d, exist_ok=True)
    run(model, proc, sf.read(files[0], dtype="float32")[0][: 16000 * 10])  # warm-up
    total_audio = total_time = 0.0
    for w in files:
        uri = os.path.basename(w)[:-4]
        audio, sr = sf.read(w, dtype="float32")
        assert sr == 16000
        total_audio += len(audio) / sr
        t = time.perf_counter()
        segs = run(model, proc, audio)
        total_time += time.perf_counter() - t
        with open(os.path.join(d, uri + ".rttm"), "w") as f:
            for s in segs:
                f.write(f"SPEAKER {uri} 1 {s['Start']:.3f} {s['End'] - s['Start']:.3f} <NA> <NA> spk{s['Speaker']} <NA> <NA>\n")
    json.dump({"audio_sec": total_audio, "proc_sec": total_time, "rtf": total_time / total_audio}, open(os.path.join(d, "timing.json"), "w"))
    print(f"{os.path.basename(d):50s} rtf {total_time / total_audio:.3f}")


if __name__ == "__main__":
    main()
