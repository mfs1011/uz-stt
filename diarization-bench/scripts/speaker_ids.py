"""Give every FLEURS clip we have a speaker id by clustering speaker embeddings (two models must agree).
Writes data/fleurs/speakers.tsv: file \t gender \t speaker. usage: speaker_ids.py <emb1.onnx> <emb2.onnx>"""
import os, sys
import numpy as np, sherpa_onnx, soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage
sys.path.insert(0, os.path.dirname(__file__))
import make_convs as mc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "data/fleurs")
have = set(os.listdir(F))
meta = {}
for sp in ("dev", "train"):
    for l in open(os.path.join(F, sp + ".tsv"), encoding="utf-8"):
        c = l.rstrip("\n").split("\t")
        if c[1] in have: meta[c[1]] = c[6]
files = sorted(meta)
def embs(model):
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=4))
    out = []
    for f in files:
        s = ext.create_stream(); s.accept_waveform(16000, mc.trim(mc.load(os.path.join(F, f)))); s.input_finished()
        v = np.array(ext.compute(s)); out.append(v / np.linalg.norm(v))
    return np.stack(out)
labels = []
for model in sys.argv[1:3]:
    E = embs(os.path.join(ROOT, model))
    Z = linkage(E, method="average", metric="cosine")
    lab = fcluster(Z, t=0.5, criterion="distance")  # cosine distance 0.5 = similarity 0.5
    labels.append(lab)
    sizes = sorted(np.bincount(lab)[1:], reverse=True)
    print(os.path.basename(model), "clusters:", len(sizes), "sizes:", sizes[:15])
a, b = labels
# agreement: pairs judged same/different identically by both clusterings
n = len(files); iu = np.triu_indices(n, 1)
sa = (a[:, None] == a[None, :])[iu]; sb = (b[:, None] == b[None, :])[iu]
print(f"pairwise agreement {np.mean(sa == sb) * 100:.2f}%")
# speaker id = cluster of model 1, kept only where model 2 puts the clip with the same majority
keep = []
for c in np.unique(a):
    idx = np.flatnonzero(a == c)
    maj = np.bincount(b[idx]).argmax()
    keep += [(files[i], meta[files[i]], f"S{c:02d}") for i in idx if b[i] == maj]
with open(os.path.join(F, "speakers.tsv"), "w") as f:
    for row in keep: f.write("\t".join(row) + "\n")
import collections
cnt = collections.Counter((g, s) for _, g, s in keep)
print("kept", len(keep), "of", n, "clips;", "speakers with >=3 clips:", sorted([(s, g, k) for (g, s), k in cnt.items() if k >= 3], key=lambda t: -t[2]))
