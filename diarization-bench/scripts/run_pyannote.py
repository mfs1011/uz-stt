"""Run pyannote speaker-diarization-community-1 over the test set.

The model is gated: accept its conditions at https://huggingface.co/pyannote/speaker-diarization-community-1 and give
a Hugging Face token in HF_TOKEN (or log in with `hf auth login`).

usage: run_pyannote.py <out_root> [oracle|auto]
"""

import glob
import json
import os
import sys
import time

import torch
from pyannote.audio import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out_root, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "auto")
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ.get("HF_TOKEN"))
    files = sorted(glob.glob(os.path.join(ROOT, "data/convs/*.wav"))) + [os.path.join(ROOT, "data/pyannote/sample.wav")]
    d = os.path.join(out_root, f"pyannote-community-1-{mode}")
    os.makedirs(d, exist_ok=True)
    import soundfile as sf

    total_audio = total_time = 0.0
    for w in files:
        uri = os.path.basename(w)[:-4]
        kw = {}
        if mode == "oracle":
            kw["num_speakers"] = len({l.split()[7] for l in open(w[:-4] + ".rttm")})
        total_audio += sf.info(w).duration
        t = time.perf_counter()
        out = pipe(w, **kw)
        total_time += time.perf_counter() - t
        ann = getattr(out, "speaker_diarization", out)
        with open(os.path.join(d, uri + ".rttm"), "w") as f:
            for turn, _, spk in ann.itertracks(yield_label=True):
                f.write(f"SPEAKER {uri} 1 {turn.start:.3f} {turn.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    json.dump({"audio_sec": total_audio, "proc_sec": total_time, "rtf": total_time / total_audio}, open(os.path.join(d, "timing.json"), "w"))
    print(f"{os.path.basename(d):50s} rtf {total_time / total_audio:.3f}")


if __name__ == "__main__":
    main()
