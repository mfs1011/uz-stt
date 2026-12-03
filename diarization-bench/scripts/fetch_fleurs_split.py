"""Stream a FLEURS uz_uz audio tar and keep wav files: all of them, or only MALE ones up to a count."""
import sys, tarfile, urllib.request, os
split, out, mode, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
gender = {}
for l in open(os.path.join(out, f"{split}.tsv"), encoding="utf-8"):
    c = l.rstrip("\n").split("\t"); gender[c[1]] = c[6]
url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/uz_uz/audio/{split}.tar.gz"
got = 0
with tarfile.open(fileobj=urllib.request.urlopen(url), mode="r|gz") as t:
    for m in t:
        if not m.isfile() or not m.name.endswith(".wav"): continue
        name = os.path.basename(m.name)
        if mode == "male" and gender.get(name) != "MALE": continue
        path = os.path.join(out, name)
        if not os.path.exists(path):
            open(path, "wb").write(t.extractfile(m).read())
        got += 1
        if got >= limit: break
print(split, mode, "kept", got)
