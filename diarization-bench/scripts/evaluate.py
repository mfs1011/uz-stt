"""Score every system folder under results/ against the reference RTTMs.

DER with a 0.25 s collar (the usual setting), overlap scored. "who-said-it errors" is DER's speaker-confusion part
alone: speech given to the wrong person (missed speech and false alarms excluded). Also: share of files with the
right number of speakers, and speed. Per-category DER shows where each system breaks.

usage: evaluate.py <results_root> [--md out.md]
"""

import collections
import glob
import json
import os
import sys

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_rttm(path):
    ann = Annotation()
    for l in open(path):
        p = l.split()
        if len(p) < 8 or p[0] != "SPEAKER":
            continue
        s, d = float(p[3]), float(p[4])
        if d > 0:
            ann[Segment(s, s + d)] = p[7]
    return ann


def category(uri):
    if uri == "sample":
        return "real_en_2spk"
    return uri.rsplit("_", 1)[0]


def main():
    results_root = sys.argv[1]
    md_out = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
    refs = {}
    for r in glob.glob(os.path.join(ROOT, "data/convs/*.rttm")) + [os.path.join(ROOT, "data/pyannote/sample.rttm")]:
        uri = os.path.basename(r)[:-5]
        refs[uri] = read_rttm(r)
    cats = sorted({category(u) for u in refs})
    rows = []
    for d in sorted(glob.glob(os.path.join(results_root, "*/"))):
        name = os.path.basename(d.rstrip("/"))
        metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        per_cat = collections.defaultdict(lambda: DiarizationErrorRate(collar=0.25, skip_overlap=False))
        right_count, n = 0, 0
        for uri, ref in refs.items():
            hp = os.path.join(d, uri + ".rttm")
            if not os.path.exists(hp):
                continue
            hyp = read_rttm(hp)
            metric(ref, hyp, uem=None)
            per_cat[category(uri)](ref, hyp)
            right_count += len(ref.labels()) == len(hyp.labels())
            n += 1
        if n == 0:
            continue
        t = json.load(open(os.path.join(d, "timing.json"))) if os.path.exists(os.path.join(d, "timing.json")) else {}
        acc = metric.accumulated_
        confusion = acc["confusion"] / acc["total"]
        rows.append((abs(metric), name, right_count, n, {c: abs(per_cat[c]) for c in cats if c in per_cat}, t.get("rtf"), confusion))
    rows.sort()
    head = f"| system | DER | who-said-it errors | speakers right | x real time | " + " | ".join(cats) + " |"
    sep = "|" + "---|" * (5 + len(cats))
    lines = [head, sep]
    for der, name, ok, n, pc, rtf, conf in rows:
        speed = f"{1 / rtf:.0f}x" if rtf else "?"
        lines.append(f"| {name} | **{100 * der:.1f}%** | {100 * conf:.1f}% | {ok}/{n} | {speed} | " + " | ".join(f"{100 * pc[c]:.1f}" if c in pc else "-" for c in cats) + " |")
    text = "\n".join(lines)
    print(text)
    if md_out:
        open(md_out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
