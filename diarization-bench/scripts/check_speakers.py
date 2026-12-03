"""Are FLEURS recordings of the same sentence id really different people? Compare speaker-embedding similarity of
  - same clip, two halves (surely the same person),
  - male vs female (surely different people),
  - same sentence id, two recordings (the assumption being checked)."""
import collections, os, random, sys
import numpy as np, sherpa_onnx, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
import make_convs as mc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=os.path.join(ROOT, sys.argv[1]), num_threads=4))
def emb(x):
    s = ext.create_stream(); s.accept_waveform(16000, x); s.input_finished()
    v = np.array(ext.compute(s)); return v / np.linalg.norm(v)
F = os.path.join(ROOT, "data/fleurs")
rows = lambda sp: [l.rstrip("\n").split("\t") for l in open(os.path.join(F, sp + ".tsv"), encoding="utf-8")]
have = set(os.listdir(F))
dev = [r for r in rows("dev") if r[1] in have]
males = sorted({r[1] for r in rows("train") if r[6] == "MALE" and r[1] in have})
by_id = collections.defaultdict(list)
for r in dev: by_id[r[0]].append(r[1])
rng = random.Random(1)
same, diff, pair = [], [], []
for f in rng.sample([r[1] for r in dev], 40):
    x = mc.trim(mc.load(os.path.join(F, f))); h = len(x) // 2
    if h > 16000 * 2: same.append(float(emb(x[:h]) @ emb(x[h:])))
for m in males:
    f = rng.choice(dev)[1]
    diff.append(float(emb(mc.load(os.path.join(F, m))) @ emb(mc.load(os.path.join(F, f)))))
for k, v in list(by_id.items())[:60]:
    if len(v) >= 2:
        pair.append(float(emb(mc.load(os.path.join(F, v[0]))) @ emb(mc.load(os.path.join(F, v[1])))))
q = lambda a: f"n={len(a):3d} min {min(a):.2f}  p10 {np.percentile(a,10):.2f}  median {np.median(a):.2f}  p90 {np.percentile(a,90):.2f}  max {max(a):.2f}"
print("same clip halves (same person):  ", q(same))
print("male vs female (different):      ", q(diff))
print("same sentence id, 2 recordings:  ", q(pair))
