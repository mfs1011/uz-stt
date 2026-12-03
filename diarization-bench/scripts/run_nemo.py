"""Run an NVIDIA Sortformer-family diarization model (NeMo) over the test set.

usage: run_nemo.py <hf_model_id> <out_root> <latency: offline|low|ultra>
Writes <out_root>/<model>-<latency>/<uri>.rttm and timing.json. CPU only (deterministic, comparable with the others).
"""

import glob
import json
import os
import sys
import time

import torch
from nemo.collections.asr.models import SortformerEncLabelModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (spkcache_len, fifo_len, chunk_len, chunk_right_context, spkcache_update_period), in 80 ms frames, from the model cards
LATENCY = {
    "nvidia/Nemotron-3-Diarization": {"offline": (264, 40, 340, 40, 300), "low": (264, 264, 9, 4, 222), "ultra": (264, 264, 3, 1, 222)},
    "default": {"offline": (188, 40, 340, 40, 300), "low": (188, 188, 6, 7, 144), "ultra": (188, 188, 3, 1, 144)},
}


def main():
    model_id, out_root, latency = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    files = sorted(glob.glob(os.path.join(ROOT, "data/convs/*.wav"))) + [os.path.join(ROOT, "data/pyannote/sample.wav")]

    m = SortformerEncLabelModel.from_pretrained(model_id, map_location="cpu")
    m.eval()
    cache, fifo, chunk, rc, upd = LATENCY.get(model_id, LATENCY["default"])[latency]
    sm = m.sortformer_modules
    sm.spkcache_len, sm.fifo_len, sm.chunk_len, sm.chunk_right_context, sm.spkcache_update_period = cache, fifo, chunk, rc, upd
    check = getattr(m, "_check_streaming_parameters", None) or getattr(sm, "_check_streaming_parameters")
    check()

    d = os.path.join(out_root, f"{model_id.split('/')[-1]}-{latency}")
    os.makedirs(d, exist_ok=True)
    m.diarize(audio=[files[0]], batch_size=1)  # warm-up, not timed
    total_audio = total_time = 0.0
    for w in files:
        uri = os.path.basename(w)[:-4]
        import soundfile as sf

        total_audio += sf.info(w).duration
        t = time.perf_counter()
        with torch.inference_mode():
            segs = m.diarize(audio=[w], batch_size=1)[0]
        total_time += time.perf_counter() - t
        with open(os.path.join(d, uri + ".rttm"), "w") as f:
            for s in segs:
                p = str(s).replace(",", " ").split()
                start, end, spk = float(p[0]), float(p[1]), p[2]
                f.write(f"SPEAKER {uri} 1 {start:.3f} {end - start:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    json.dump({"audio_sec": total_audio, "proc_sec": total_time, "rtf": total_time / total_audio}, open(os.path.join(d, "timing.json"), "w"))
    print(f"{os.path.basename(d):50s} rtf {total_time / total_audio:.3f}")


if __name__ == "__main__":
    main()
