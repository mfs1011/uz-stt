"""Clean speed test on 3 conversations (228 s of audio), one system at a time, 4 threads. usage: speed.py nemotron|sherpa"""
import os, sys, time
import soundfile as sf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [os.path.join(ROOT, "data/convs", f + ".wav") for f in ("uz3_MFF_0", "uz2_FF_0", "uz4_MMFF_0")]
audio = [sf.read(f, dtype="float32")[0] for f in FILES]
total = sum(len(a) for a in audio) / 16000
if sys.argv[1] == "nemotron":
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, os.path.dirname(__file__))
    import run_nemotron_hf as r
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    model = AutoModelForAudioFrameClassification.from_pretrained(r.MID).eval()
    for mode in ("offline", "low_latency"):
        proc = AutoProcessor.from_pretrained(r.MID)
        run = r.offline
        if mode != "offline":
            proc.set_streaming_mode(mode); run = r.streaming
        run(model, proc, audio[0][:160000])
        t = time.perf_counter()
        for a in audio: run(model, proc, a)
        el = time.perf_counter() - t
        print(f"Nemotron {mode:12s} {el:6.1f}s for {total:.0f}s audio -> {total / el:5.1f}x real time")
else:
    os.environ["THREADS"] = "4"
    sys.path.insert(0, os.path.dirname(__file__))
    import run_sherpa as r
    r.THREADS = 4
    sd = {}
    t = time.perf_counter()
    for f, a in zip(FILES, audio):
        n = len({l.split()[7] for l in open(f[:-4] + ".rttm")})
        sd.setdefault(n, r.make(os.path.join(ROOT, "models/nemo_en_titanet_large.onnx"), n, 0.5)).process(a)
    el = time.perf_counter() - t
    print(f"sherpa titanet (known count) {el:6.1f}s for {total:.0f}s audio -> {total / el:5.1f}x real time")
