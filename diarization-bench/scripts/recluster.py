"""Re-cluster sherpa-onnx's segments with one TitaNet embedding per segment.

Why: sherpa-onnx (like pyannote) embeds each *local* speaker of a 10 s window, as decided by the segmentation model.
When that model takes two similar voices in one window for the same person (a female IVR robot followed by a female
operator), both share one embedding and can never be split later. Embedding every final segment on its own fixes
that: the robot and the operator are then two points, 0.32 apart in cosine similarity.

Segments of at least MIN_EMB seconds are embedded and clustered (average linkage, cosine) into k groups, then refined
k-means style with duration-weighted centroids. Shorter segments carry too little voice for a reliable embedding: they
go to the nearest centroid.

usage: recluster.py <in_folder> <out_folder>       (k = the number of speakers in each input RTTM)
"""

import os
import sys

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, os.path.dirname(__file__))
import run_sherpa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = os.path.join(ROOT, "models/nemo_en_titanet_large.onnx")
MIN_EMB = float(os.environ.get("MIN_EMB", "1.5"))
# short segments: "emb" nearest centroid; "map" the new cluster of their old label; "mix" (default): "emb", but "map"
# when the segment overlaps another one (then its audio holds two voices and its embedding is not reliable)
SHORT = os.environ.get("SHORT", "mix")
SR = 16000


def recluster(x, segs, k, embed, min_emb=MIN_EMB):
    """segs: [(start, end, speaker)]; returns the same segments with new speaker labels 0..k-1."""
    if k < 2 or not segs:
        return segs
    dur = np.array([e - s for s, e, _ in segs])
    long = [i for i in range(len(segs)) if dur[i] >= min_emb]
    if len(long) < k:
        return segs
    E = {i: embed(x[int(segs[i][0] * SR) : int(segs[i][1] * SR)]) for i in range(len(segs)) if dur[i] >= 0.4}
    X = np.stack([E[i] for i in long])
    lab = fcluster(linkage(X, "average", metric="cosine"), k, "maxclust") - 1
    for _ in range(10):  # refine: duration-weighted centroids, reassign
        C = []
        for c in range(k):
            m = lab == c
            if not m.any():
                return segs
            v = (X[m] * dur[long][m][:, None]).sum(0)
            C.append(v / np.linalg.norm(v))
        C = np.stack(C)
        new = (X @ C.T).argmax(1)
        if (new == lab).all() or len(set(new.tolist())) < k:
            break
        lab = new
    out_lab = {i: int(l) for i, l in zip(long, lab)}
    # old label -> the new cluster that got most of its long speech
    votes = {}
    for i in long:
        votes.setdefault(segs[i][2], np.zeros(k))[out_lab[i]] += dur[i]
    old_map = {o: int(v.argmax()) for o, v in votes.items()}
    # short segments. One that overlaps another segment is a second voice there, so never that segment's speaker.
    for i in range(len(segs)):
        if i in out_lab:
            continue
        s, e, old = segs[i]
        banned = {out_lab[j] for j in long if segs[j][0] < e and s < segs[j][1]}
        if i in E and (SHORT == "emb" or (SHORT == "mix" and not banned)):
            score = C @ E[i]
        else:
            score = np.zeros(k)
            if old in old_map:
                score[old_map[old]] = 1.0
            elif i in E:
                score = C @ E[i]
        for b in banned:
            if len(banned) < k:
                score[b] = -9.0
        out_lab[i] = int(score.argmax())
    return [(s, e, out_lab[i]) for i, (s, e, _) in enumerate(segs)]


def make_embed(model=EMB, threads=4):
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=threads))

    def embed(a):
        st = ext.create_stream()
        st.accept_waveform(SR, a)
        st.input_finished()
        v = np.array(ext.compute(st))
        return v / np.linalg.norm(v)

    return embed


def read_rttm(path):
    out = []
    for l in open(path):
        p = l.split()
        out.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return sorted(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    embed = make_embed()
    for uri, w, n_ref in run_sherpa.test_files():
        x, _ = sf.read(w, dtype="float32")
        segs = read_rttm(os.path.join(src, uri + ".rttm"))
        k = len({s for _, _, s in segs})
        new = recluster(x, segs, k, embed)
        with open(os.path.join(dst, uri + ".rttm"), "w") as f:
            for s, e, spk in new:
                f.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> spk{spk} <NA> <NA>\n")
        print(uri, "k =", k, flush=True)


if __name__ == "__main__":
    main()
