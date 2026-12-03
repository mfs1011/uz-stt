"""Better speaker counting for the hybrid: several counters vote, then the voice embeddings check the candidates.

Nemotron offline tends to undercount (3 for 4 people, 5 for 6). Candidate counts come from Nemotron offline,
Nemotron streaming and Sortformer v2.1 (their RTTMs in results/). Two strategies:
  max         the largest candidate count;
  silhouette  split with sherpa-onnx + TitaNet for every candidate k (and the largest + 1), embed each output
              segment, and keep the k whose clusters separate best (mean cosine silhouette). A k that leaves a speaker
              with under 2 s of speech is rejected.
Writes results/sherpa-titanet-count-<strategy>/ and prints the counts chosen.

usage: smart_count.py <out_root>
"""

import glob
import json
import os
import sys
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
import run_sherpa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = os.path.join(ROOT, "models/nemo_en_titanet_large.onnx")
COUNTERS = ["Nemotron-3-Diarization-offline", "Nemotron-3-Diarization-low_latency", "diar_streaming_sortformer_4spk-v2.1-offline"]
MIN_SPEAKER_SEC = 2.0
MIN_SEG_SEC = 1.0


def count(folder, uri):
    return len({l.split()[7] for l in open(os.path.join(folder, uri + ".rttm"))})


def silhouette(X, labels):
    """Mean cosine silhouette; X rows are unit vectors."""
    D = 1.0 - X @ X.T
    s = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        if not same.any():
            s.append(0.0)
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == l].mean() for l in set(labels.tolist()) if l != labels[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def main():
    out_root = sys.argv[1]
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=EMB, num_threads=4))

    def embed(x):
        st = ext.create_stream()
        st.accept_waveform(16000, x)
        st.input_finished()
        v = np.array(ext.compute(st))
        return v / np.linalg.norm(v)

    splitters = {}

    def split(x, k):
        if k not in splitters:
            splitters[k] = run_sherpa.make(EMB, k, 0.5)
        return [(r.start, r.end, r.speaker) for r in splitters[k].process(x).sort_by_start_time()]

    dirs = {s: os.path.join(out_root, f"sherpa-titanet-count-{s}") for s in ("max", "silhouette")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    timing = {s: 0.0 for s in dirs}
    total_audio = 0.0
    for uri, w, n_ref in run_sherpa.test_files():
        x, _ = sf.read(w, dtype="float32")
        total_audio += len(x) / 16000
        cands = sorted({count(os.path.join(out_root, c), uri) for c in COUNTERS})
        t = time.perf_counter()
        results = {}
        for k in sorted(set(cands) | {max(cands) + 1}):
            segs = split(x, k)
            if k == 1:
                results[k] = (segs, 0.0)
                continue
            per_spk = {}
            for s, e, spk in segs:
                per_spk[spk] = per_spk.get(spk, 0.0) + e - s
            if len(per_spk) < k or min(per_spk.values()) < MIN_SPEAKER_SEC:
                results[k] = (segs, -1.0)  # a speaker with almost no speech: not a real one
                continue
            long = [(s, e, spk) for s, e, spk in segs if e - s >= MIN_SEG_SEC]
            if len({spk for _, _, spk in long}) < 2:
                results[k] = (segs, -1.0)
                continue
            X = np.stack([embed(x[int(s * 16000) : int(e * 16000)]) for s, e, _ in long])
            results[k] = (segs, silhouette(X, np.array([spk for _, _, spk in long])))
        el = time.perf_counter() - t
        pick = {"max": max(cands)}
        valid = {k: sc for k, (_, sc) in results.items() if sc > -1.0}
        pick["silhouette"] = max(valid, key=lambda k: (valid[k], -k)) if valid else max(cands)
        for strat, k in pick.items():
            timing[strat] += el
            with open(os.path.join(dirs[strat], uri + ".rttm"), "w") as f:
                for s, e, spk in results[k][0]:
                    f.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> spk{spk} <NA> <NA>\n")
        scores = " ".join(f"k={k}:{sc:+.3f}" for k, (_, sc) in sorted(results.items()))
        print(f"{uri:16s} true={n_ref} candidates={cands} max={pick['max']} silhouette={pick['silhouette']}   [{scores}]", flush=True)
    for strat, d in dirs.items():
        json.dump({"audio_sec": total_audio, "proc_sec": timing[strat], "rtf": timing[strat] / total_audio}, open(os.path.join(d, "timing.json"), "w"))


if __name__ == "__main__":
    main()
