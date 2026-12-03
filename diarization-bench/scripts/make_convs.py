"""Build synthetic multi-speaker Uzbek conversations from FLEURS clips, with exact reference RTTM.

FLEURS has no speaker ids, and recordings of one sentence are often the same person (checked: check_speakers.py).
Speaker ids come from data/fleurs/speakers.tsv (speaker_ids.py: embeddings of two models, clustered, 99.7% agreement).
Each speaker contributes several of its clips, cut at internal pauses into turns, interleaved with short gaps (or
overlaps).

usage: make_convs.py <fleurs_dir> <out_dir>
"""

import collections
import os
import random
import subprocess
import sys

import numpy as np
import soundfile as sf

SR = 16000
FRAME = 320  # 20 ms


def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, (path, sr)
    return x


def speech_mask(x):
    n = len(x) // FRAME
    rms = np.sqrt(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms)
    return db > (db.max() - 35)


def trim(x):
    m = speech_mask(x)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return x[:0]
    a, b = max(idx[0] - 2, 0), min(idx[-1] + 3, len(m))
    return x[a * FRAME : b * FRAME]


def split_turns(x, max_turns=3, min_len=1.5):
    """Cut at the longest internal pauses (>= 0.12 s) into up to max_turns pieces of >= min_len s."""
    x = trim(x)
    m = speech_mask(x)
    pauses, run = [], 0
    for i, s in enumerate(m):
        if not s:
            run += 1
        else:
            if run >= 6:
                pauses.append((run, i - run // 2))
            run = 0
    pauses.sort(reverse=True)
    cuts = []
    for _, mid in pauses:
        cand = sorted(cuts + [mid])
        bounds = [0] + cand + [len(m)]
        if all((bounds[k + 1] - bounds[k]) * FRAME / SR >= min_len for k in range(len(bounds) - 1)):
            cuts = cand
        if len(cuts) >= max_turns - 1:
            break
    bounds = [0] + sorted(cuts) + [len(m)]
    return [trim(x[bounds[k] * FRAME : bounds[k + 1] * FRAME]) for k in range(len(bounds) - 1)]


def build(name, speakers, out_dir, rng, overlap=False):
    """speakers: list of (label, [wav paths of that one person]). Each clip is cut into up to 2 turns; turns are
    interleaved at random, never the same speaker twice in a row when it can be avoided. Writes name.wav/.rttm."""
    turns = {lab: [t for p in paths for t in split_turns(load(p), max_turns=2) if len(t) > 0] for lab, paths in speakers}
    order, last = [], None
    while any(turns.values()):
        cands = [l for l, t in turns.items() if t and l != last] or [l for l, t in turns.items() if t]
        lab = rng.choices(cands, weights=[len(turns[l]) for l in cands])[0]
        order.append((lab, turns[lab].pop(0)))
        last = lab
    t, segs, pieces = 0.5, [], []
    for i, (lab, audio) in enumerate(order):
        if i > 0:
            if overlap and rng.random() < 0.5:
                t -= rng.uniform(0.4, 1.0)  # start before the previous speaker finished
            else:
                t += rng.uniform(0.2, 0.8)
        t = max(t, 0.0)
        segs.append((t, len(audio) / SR, lab))
        pieces.append((int(t * SR), audio))
        t += len(audio) / SR
    total = int((t + 0.5) * SR)
    mix = np.zeros(total, dtype=np.float32)
    for start, audio in pieces:
        a = audio / (np.abs(audio).max() + 1e-9) * 0.5  # same loudness for everyone
        mix[start : start + len(a)] += a
    mix /= max(1.0, np.abs(mix).max() / 0.9)
    sf.write(os.path.join(out_dir, name + ".wav"), mix, SR)
    with open(os.path.join(out_dir, name + ".rttm"), "w") as f:
        for start, dur, lab in segs:
            f.write(f"SPEAKER {name} 1 {start:.3f} {dur:.3f} <NA> <NA> {lab} <NA> <NA>\n")
    return len(set(l for _, _, l in segs)), total / SR


def telegramize(src_wav, dst_wav, rng):
    """Voice-message conditions: background noise + Opus at 16 kbit/s, decoded back to 16 kHz wav."""
    x = load(src_wav)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, len(x)).astype(np.float32)
    snr_db = 15
    p_sig = np.mean(x[np.abs(x) > 0.01] ** 2)
    x = x + noise * np.sqrt(p_sig / 10 ** (snr_db / 10))
    tmp = dst_wav + ".noisy.wav"
    sf.write(tmp, np.clip(x, -1, 1), SR)
    ogg = dst_wav + ".ogg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:a", "libopus", "-b:a", "16k", ogg], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ogg, "-ar", "16000", "-ac", "1", dst_wav], check=True)
    os.remove(tmp)
    os.remove(ogg)


def main():
    fleurs, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = random.Random(7)
    by_spk = collections.defaultdict(list)
    gender = {}
    for l in open(os.path.join(fleurs, "speakers.tsv"), encoding="utf-8"):
        f, g, spk = l.rstrip("\n").split("\t")
        if sf.info(os.path.join(fleurs, f)).duration >= 4.0:
            by_spk[spk].append(os.path.join(fleurs, f))
            gender[spk] = g
    for v in by_spk.values():
        rng.shuffle(v)
    males = sorted([s for s in by_spk if gender[s] == "MALE" and len(by_spk[s]) >= 3], key=lambda s: -len(by_spk[s]))
    females = sorted([s for s in by_spk if gender[s] == "FEMALE" and len(by_spk[s]) >= 6], key=lambda s: -len(by_spk[s]))
    print("males", [(s, len(by_spk[s])) for s in males], "females", [(s, len(by_spk[s])) for s in females])
    M, Fm = males[:3], females[:3]

    def take(spk, n):
        """n clips of this speaker not used yet (the male speakers have few: reuse them when they run out)."""
        pool = by_spk[spk]
        got = [pool.pop() for _ in range(min(n, len(pool) - 1))] if len(pool) > n else list(pool[:n])
        return got

    made = []
    P = lambda spks, n: [(s, take(s, n)) for s in spks]  # noqa: E731
    for v in range(3):
        made.append(build(f"uz2_MF_{v}", P([M[v], Fm[v]], 3), out, rng))
        made.append(build(f"uz2_FF_{v}", P([Fm[v], Fm[(v + 1) % 3]], 3), out, rng))
        made.append(build(f"uz3_MFF_{v}", P([M[v], Fm[v], Fm[(v + 1) % 3]], 2), out, rng))
        made.append(build(f"uz4_MMFF_{v}", P([M[v], M[(v + 1) % 3], Fm[v], Fm[(v + 1) % 3]], 2), out, rng))
        made.append(build(f"uz3_overlap_{v}", P([M[(v + 2) % 3], Fm[v], Fm[(v + 2) % 3]], 2), out, rng, overlap=True))
    made.append(build("uz6_MMMFFF_0", P(M + Fm, 2), out, rng))
    for v in range(3):
        src = os.path.join(out, f"uz3_MFF_{v}")
        telegramize(src + ".wav", os.path.join(out, f"uz3_telegram_{v}.wav"), rng)
        with open(src + ".rttm") as f, open(os.path.join(out, f"uz3_telegram_{v}.rttm"), "w") as g:
            g.write(f.read().replace(f"uz3_MFF_{v}", f"uz3_telegram_{v}"))
    print(f"{len(made) + 3} conversations; without the 3 telegram copies {sum(d for _, d in made) / 60:.1f} min of audio")


if __name__ == "__main__":
    main()
