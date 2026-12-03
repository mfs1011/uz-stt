"""Run sherpa-onnx speaker diarization (pyannote segmentation-3.0 + a speaker embedding model) over the test set.

usage: run_sherpa.py <embedding.onnx> <out_root> [oracle|auto:<threshold>|count:<results folder>]...
  oracle: the true number of speakers; count:<folder>: the number of speakers another system found (its RTTMs).
Writes <out_root>/sherpa-<embedding>-<mode>/<uri>.rttm and timing.json.
"""

import glob
import json
import os
import sys
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = os.path.join(ROOT, "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
THREADS = int(os.environ.get("THREADS", "4"))


def test_files():
    files = sorted(glob.glob(os.path.join(ROOT, "data/convs/*.wav"))) + [os.path.join(ROOT, "data/pyannote/sample.wav")]
    out = []
    for w in files:
        rttm = w[:-4] + ".rttm"
        speakers = {l.split()[7] for l in open(rttm)}
        out.append((os.path.basename(w)[:-4], w, len(speakers)))
    return out


def make(emb, num_clusters, threshold):
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG), num_threads=THREADS
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=THREADS),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_clusters, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    assert cfg.validate(), "bad config"
    return sherpa_onnx.OfflineSpeakerDiarization(cfg)


def main():
    emb, out_root, modes = sys.argv[1], sys.argv[2], sys.argv[3:]
    name = os.path.basename(emb)[:-5]
    files = test_files()
    audio = {}
    for uri, w, _ in files:
        x, sr = sf.read(w, dtype="float32")
        assert sr == 16000
        audio[uri] = x if x.ndim == 1 else x.mean(axis=1)
    for mode in modes:
        label = "count-from-" + mode.split(":", 1)[1] if mode.startswith("count:") else mode.replace(":", "")
        d = os.path.join(out_root, f"sherpa-{name}-{label}")
        os.makedirs(d, exist_ok=True)
        cache = {}
        total_audio = total_time = 0.0
        for uri, _, n_ref in files:
            if mode == "oracle":
                key = (n_ref, 0.5)
            elif mode.startswith("count:"):
                other = os.path.join(out_root, mode.split(":", 1)[1], uri + ".rttm")
                key = (max(1, len({l.split()[7] for l in open(other)})), 0.5)
            else:
                key = (-1, float(mode.split(":")[1]))
            if key not in cache:
                cache[key] = make(emb, *key)
            sd = cache[key]
            x = audio[uri]
            t = time.perf_counter()
            res = sd.process(x).sort_by_start_time()
            total_time += time.perf_counter() - t
            total_audio += len(x) / 16000
            with open(os.path.join(d, uri + ".rttm"), "w") as f:
                for r in res:
                    f.write(f"SPEAKER {uri} 1 {r.start:.3f} {r.end - r.start:.3f} <NA> <NA> spk{r.speaker} <NA> <NA>\n")
        json.dump({"audio_sec": total_audio, "proc_sec": total_time, "rtf": total_time / total_audio}, open(os.path.join(d, "timing.json"), "w"))
        print(f"{os.path.basename(d):70s} rtf {total_time / total_audio:.3f}")


if __name__ == "__main__":
    main()
