"""Speaker diarization sidecar for uz-stt: who spoke when.

Most accurate setup found in diarization-bench/RESULTS.md ("count-max"): three models count the speakers
(Nemotron-3-Diarization offline, Nemotron-3-Diarization streaming, Sortformer 4spk v2.1); each one tends to miss a
person now and then, never in the same file, so the largest count wins (a "speaker" with under 1 s of speech is not
counted). Then sherpa-onnx (pyannote segmentation-3.0 + TitaNet-large embeddings) splits the audio between exactly
that many. With a known count (?speakers=N) the counting is skipped.

Last, every segment is embedded on its own and the segments are clustered again (recluster below). sherpa-onnx embeds
each *local* speaker of a 10 s window as its segmentation model sees them, and that model can take two similar voices
in one window for one person (a female IVR robot, then a female operator): they then share one embedding and can never
be split. On the benchmark this step cut wrong-speaker errors from 2.0% to 0.7%.

Overlap: where two people talk at once, the segments of both cover that time. In auto mode the Nemotron streaming
counter's own overlaps are added too (add_overlaps): on the synthetic overlap test that found 35% of the overlapped
time instead of 28%, at 97.5% precision, and DER went from 10.6% to 10.4%.

Known voices: every diarizer/voices/<Name>.wav (16 kHz mono, a few seconds of that voice alone; <Name>.2.wav for a
second sample) is embedded at start. Before reclustering, a segment that matches one (cosine >= KNOWN_SIM) is given that
name and kept out of the clustering, and the count drops by one for each voice found. An IVR robot is the clear case:
the same recorded voice in every call (0.93 between two calls), while the operators are at 0.35-0.45 from it.

  GET  /health
  GET  /progress?job=ID        {"stage": "count-stream", "stage_progress": 0.4, "progress": 0.31, "elapsed": 12.5, ...}
  POST /diarize[?speakers=N][&job=ID]   body: 16 kHz mono f32 little-endian PCM
       -> {"speakers": 2, "method": "...", "segments": [{"start": 0.5, "end": 3.2, "speaker": 0}, ...],
           "pitch": {"0": 186.0, "1": 130.1}, "seconds": 1.2}
       pitch: each speaker's median voice pitch in Hz (under ~170 Hz usually a man), when there is enough voiced speech

usage: python diarizer/service.py   (env: DIARIZER_PORT 8081, DIARIZER_HOST 127.0.0.1, THREADS 4)
"""

import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import sherpa_onnx
import soundfile as sf
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from nemo.collections.asr.models import SortformerEncLabelModel
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = int(os.environ.get("THREADS", "4"))
NEMOTRON = "nvidia/Nemotron-3-Diarization"
SORTFORMER = "nvidia/diar_streaming_sortformer_4spk-v2.1"
MIN_COUNTED_SEC = 1.0  # a counter's speaker with less speech than this is noise, not a person
MAX_SPEAKERS = 8
MAX_BYTES = 4 * 16000 * 60 * 60  # one hour of audio
MIN_EMB_SEC = 1.5  # shorter segments are too short for a reliable voice embedding to cluster on
VOICES_DIR = os.environ.get("VOICES_DIR", os.path.join(HERE, "voices"))
KNOWN_SIM = float(os.environ.get("KNOWN_SIM", "0.7"))  # a segment this close to a known voice is that voice
MIN_KNOWN_SEC = 0.8  # shorter segments are not matched against known voices

torch.set_num_threads(THREADS)
LOCK = threading.Lock()  # one diarization at a time: the models use all THREADS

# Share of the total time each stage takes (measured on M4: the streaming counter is the slow one).
PLAN_COUNT = [("count-nemotron", 0.04), ("count-stream", 0.61), ("count-sortformer", 0.13), ("split", 0.17), ("recluster", 0.05)]
PLAN_GIVEN = [("split", 0.8), ("recluster", 0.2)]


class Progress:
    """Where one diarization is; read by GET /progress while POST /diarize works."""

    def __init__(self):
        self.plan, self.stage, self.frac, self.t0, self.expected = PLAN_GIVEN, "queued", 0.0, time.time(), None
        self.started = time.time()
        self.speakers = None

    def begin(self, plan):
        self.plan = plan

    def enter(self, stage, expected_sec=None):
        """expected_sec: for a stage with no progress hook, estimate its progress from the time it usually takes."""
        self.stage, self.frac, self.t0, self.expected = stage, 0.0, time.time(), expected_sec

    def update(self, frac):
        self.frac = max(0.0, min(1.0, frac))

    def as_dict(self):
        frac = self.frac
        if self.expected:
            frac = min(0.95, (time.time() - self.t0) / self.expected)
        done = 0.0
        total = 0.0
        for key, w in self.plan:
            if key == self.stage:
                total = done + w * frac
                break
            done += w
        else:
            total = 1.0 if self.stage == "done" else 0.0
        return {"stage": self.stage, "stage_progress": round(frac, 3), "progress": round(total, 3),
                "elapsed": round(time.time() - self.started, 1), "speakers": self.speakers}


JOBS = {}  # job id -> Progress


def median_f0(x, sr=16000):
    """Median pitch (Hz) of the voiced 40 ms frames of x, by normalized autocorrelation; None with too little voice.

    On two real calls: women 186-262 Hz (the IVR robot 258-262), men 130 and 157 Hz.
    """
    n, hop = 640, 320
    lo, hi = sr // 400, sr // 60  # lags for 400 Hz .. 60 Hz
    win = np.hanning(n)
    f0s = []
    for i in range(0, len(x) - n, hop):
        fr = x[i : i + n] - x[i : i + n].mean()
        if (fr**2).mean() < 1e-6:
            continue
        spec = np.fft.rfft(fr * win, 2 * n)
        r = np.fft.irfft(spec * np.conj(spec))[:n]
        if r[0] <= 0:
            continue
        seg = r[lo:hi] / r[0]
        best = seg.max()
        if best < 0.5:
            continue
        # the shortest lag nearly as strong as the best, so a multiple of the period (an octave too low) is not taken
        peaks = [j for j in range(len(seg)) if seg[j] >= 0.85 * best and (j == 0 or seg[j] >= seg[j - 1]) and (j + 1 >= len(seg) or seg[j] >= seg[j + 1])]
        f0s.append(sr / (lo + (peaks[0] if peaks else int(seg.argmax()))))
    return round(float(np.median(f0s)), 1) if len(f0s) >= 20 else None


def add_overlaps(segs, other, dur, step=0.01):
    """Add the overlaps another diarization found: map each of its speakers to ours by the time they talk alone in
    both, then where it hears two or more at once, mark the mapped speakers as talking in ours. Known voices (the
    IVR robot) get nothing added: a recorded prompt does not talk over people, and on a real call the mapping put
    the robot into the operator's overlaps. (segments, seconds of overlap added)."""
    T = int(dur / step) + 2

    def act(ss):
        out = {}
        for s in ss:
            out.setdefault(s["speaker"], np.zeros(T, bool))[int(s["start"] / step) : int(s["end"] / step)] = True
        return out

    A, B = act(segs), act(other)
    if not A or not B:
        return segs, 0.0
    names = {s["speaker"]: s.get("name") for s in segs}
    nb = sum(v.astype(int) for v in B.values())
    na = sum(v.astype(int) for v in A.values())
    before = (na >= 2).sum()
    for kb, vb in B.items():
        alone = vb & (nb == 1)
        best = max(A, key=lambda ka: (A[ka] & alone).sum())
        if (A[best] & alone).sum() > 0.5 * alone.sum() and not names.get(best):
            A[best] |= vb & (nb >= 2)
    out = []
    for k, a in A.items():
        d = np.diff(np.concatenate([[0], a.astype(np.int8), [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            seg = {"start": round(s * step, 2), "end": round(e * step, 2), "speaker": int(k)}
            if names.get(k):
                seg["name"] = names[k]
            out.append(seg)
    na = sum(v.astype(int) for v in A.values())
    return sorted(out, key=lambda s: s["start"]), float(((na >= 2).sum() - before) * step)


def pitch_by_speaker(audio, segs, max_sec=60.0):
    """{speaker: median pitch} over at most max_sec of each speaker's speech."""
    parts = {}
    for s in segs:
        have = sum(len(p) for p in parts.get(s["speaker"], [])) / 16000
        if have < max_sec:
            parts.setdefault(s["speaker"], []).append(audio[int(s["start"] * 16000) : int(s["end"] * 16000)])
    out = {}
    for spk, p in parts.items():
        f0 = median_f0(np.concatenate(p))
        if f0:
            out[str(spk)] = f0
    return out


class Diarizer:
    def __init__(self):
        t = time.perf_counter()
        self.proc = AutoProcessor.from_pretrained(NEMOTRON)
        self.proc_stream = AutoProcessor.from_pretrained(NEMOTRON)
        self.proc_stream.set_streaming_mode("low_latency")
        self.nemotron = AutoModelForAudioFrameClassification.from_pretrained(NEMOTRON).eval()
        self.sortformer = SortformerEncLabelModel.from_pretrained(SORTFORMER, map_location="cpu").eval()
        sm = self.sortformer.sortformer_modules  # offline settings from its model card
        sm.spkcache_len, sm.fifo_len, sm.chunk_len, sm.chunk_right_context, sm.spkcache_update_period = 188, 40, 340, 40, 300
        self.sherpa = {}
        self.embedder = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=os.path.join(HERE, "models/nemo_en_titanet_large.onnx"), num_threads=THREADS))
        self.voices = self.load_voices()
        self.count_speakers(np.zeros(32000, dtype=np.float32))  # warm-up
        print(f"diarizer ready in {time.perf_counter() - t:.1f}s", flush=True)

    @staticmethod
    def speakers_in(segs):
        talk = {}
        for s in segs:
            talk[s["speaker"]] = talk.get(s["speaker"], 0.0) + s["end"] - s["start"]
        return sum(1 for v in talk.values() if v >= MIN_COUNTED_SEC)

    def nemotron_segments(self, audio):
        inputs = self.proc(audio, sampling_rate=16000)
        with torch.inference_mode():
            logits = self.nemotron(**inputs).logits
        segs = self.proc.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]
        return [{"start": float(s["Start"]), "end": float(s["End"]), "speaker": int(s["Speaker"])} for s in segs]

    def nemotron_stream_segments(self, audio, report=lambda f: None):
        p = self.proc_stream
        if len(audio) < p.num_samples_first_audio_chunk:
            return []
        # the chunk boundaries first, so progress can be counted
        bounds = [(0, p.num_samples_first_audio_chunk, "first")]
        mel = p.num_mel_frames_per_step
        start = p.audio_chunk_start(mel)
        while (end := start + p.num_samples_per_audio_chunk) <= audio.shape[0]:
            bounds.append((start, end, "mid"))
            mel += p.num_mel_frames_per_step
            start = p.audio_chunk_start(mel)
        bounds.append((start, len(audio), "last"))

        cache, logits = None, []
        with torch.inference_mode():
            for i, (a, b, kind) in enumerate(bounds):
                inputs = p(audio[a:b], sampling_rate=16000, is_streaming=True, is_first_audio_chunk=kind == "first", **({"is_last_audio_chunk": True} if kind == "last" else {}))
                out = self.nemotron(**inputs, speaker_cache=cache)
                logits.append(out.logits)
                cache = out.speaker_cache
                report((i + 1) / len(bounds))
        segs = p.extract_speaker_dict(torch.cat(logits, dim=1))[0]
        return [{"start": float(s["Start"]), "end": float(s["End"]), "speaker": int(s["Speaker"])} for s in segs]

    def sortformer_segments(self, audio):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            sf.write(f.name, audio, 16000)
            with torch.inference_mode():
                rows = self.sortformer.diarize(audio=[f.name], batch_size=1)[0]
        segs = []
        for r in rows:
            a, b, spk = str(r).replace(",", " ").split()[:3]
            segs.append({"start": float(a), "end": float(b), "speaker": int(spk.rsplit("_", 1)[-1])})
        return segs

    def count_speakers(self, audio, prog=None):
        """(count, Nemotron's own segments, the three counts, the Nemotron streaming segments)."""
        prog = prog or Progress()
        dur = len(audio) / 16000
        prog.enter("count-nemotron", expected_sec=0.03 * dur + 0.3)
        nem = self.nemotron_segments(audio)
        counts = {"nemotron": self.speakers_in(nem)}
        prog.enter("count-stream")
        stream = self.nemotron_stream_segments(audio, prog.update)
        counts["nemotron-stream"] = self.speakers_in(stream)
        prog.enter("count-sortformer", expected_sec=0.08 * dur + 1.0)
        try:
            counts["sortformer"] = self.speakers_in(self.sortformer_segments(audio))
        except Exception as e:  # too short for it, or similar: the other two still count
            print(f"sortformer skipped: {e}", flush=True)
        return max(counts.values()), nem, counts, stream

    def splitter(self, n):
        if n not in self.sherpa:
            cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=os.path.join(HERE, "models/pyannote-segmentation-3.0.onnx")),
                    num_threads=THREADS,
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=os.path.join(HERE, "models/nemo_en_titanet_large.onnx"), num_threads=THREADS),
                clustering=sherpa_onnx.FastClusteringConfig(num_clusters=n, threshold=0.5),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            self.sherpa[n] = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        return self.sherpa[n]

    def embed(self, audio):
        st = self.embedder.create_stream()
        st.accept_waveform(16000, audio)
        st.input_finished()
        v = np.array(self.embedder.compute(st))
        return v / np.linalg.norm(v)

    def load_voices(self):
        """[(name, embedding)] from VOICES_DIR/*.wav; Robot.wav and Robot.2.wav are both "Robot"."""
        out = []
        if os.path.isdir(VOICES_DIR):
            for f in sorted(os.listdir(VOICES_DIR)):
                if not f.lower().endswith(".wav"):
                    continue
                x, sr = sf.read(os.path.join(VOICES_DIR, f), dtype="float32", always_2d=True)
                if sr != 16000:
                    raise SystemExit(f"{f}: needs 16 kHz mono (ffmpeg -i in -ac 1 -ar 16000 {f})")
                out.append((f.split(".")[0], self.embed(x.mean(axis=1))))
        print(f"known voices: {', '.join(n for n, _ in out) or 'none'}", flush=True)
        return out

    def match_known(self, audio, segs):
        """{segment index: name} for segments that sound like a known voice."""
        found = {}
        if not self.voices:
            return found
        for i, s in enumerate(segs):
            if s["end"] - s["start"] < MIN_KNOWN_SEC:
                continue
            v = self.embed(audio[int(s["start"] * 16000) : int(s["end"] * 16000)])
            sim, name = max((float(v @ e), n) for n, e in self.voices)
            if sim >= KNOWN_SIM:
                found[i] = name
        return found

    def recluster(self, audio, segs, k, report=lambda f: None):
        """Give sherpa's segments new speakers: one embedding per segment, clustered into k groups.

        Segments of at least MIN_EMB_SEC are clustered (average linkage on cosine distance), then refined k-means style
        with duration-weighted centroids. A shorter segment goes to the nearest centroid; if it overlaps another
        segment, its audio holds two voices, so it keeps the new speaker of its old label instead, and never takes the
        speaker of the segment it overlaps. Returns segs unchanged when there is too little to work with.
        """
        if k < 2 or not segs:
            return segs, False
        dur = np.array([s["end"] - s["start"] for s in segs])
        long = [i for i in range(len(segs)) if dur[i] >= MIN_EMB_SEC]
        if len(long) < k:
            return segs, False
        todo = [i for i in range(len(segs)) if dur[i] >= 0.4]
        E = {}
        for n, i in enumerate(todo):
            E[i] = self.embed(audio[int(segs[i]["start"] * 16000) : int(segs[i]["end"] * 16000)])
            report((n + 1) / len(todo))
        X = np.stack([E[i] for i in long])
        w = dur[long][:, None]
        lab = fcluster(linkage(X, "average", metric="cosine"), k, "maxclust") - 1
        for _ in range(10):
            if len(set(lab.tolist())) < k:
                return segs, False
            C = np.stack([(lambda v: v / np.linalg.norm(v))((X[lab == c] * w[lab == c]).sum(0)) for c in range(k)])
            new = (X @ C.T).argmax(1)
            if (new == lab).all() or len(set(new.tolist())) < k:
                break
            lab = new
        out = {i: int(l) for i, l in zip(long, lab)}
        votes = {}
        for i in long:
            votes.setdefault(segs[i]["speaker"], np.zeros(k))[out[i]] += dur[i]
        old_map = {o: int(v.argmax()) for o, v in votes.items()}
        for i in range(len(segs)):
            if i in out:
                continue
            s, e = segs[i]["start"], segs[i]["end"]
            banned = {out[j] for j in long if segs[j]["start"] < e and s < segs[j]["end"]}
            if i in E and not banned:
                score = C @ E[i]
            else:
                score = np.zeros(k)
                if segs[i]["speaker"] in old_map:
                    score[old_map[segs[i]["speaker"]]] = 1.0
                elif i in E:
                    score = C @ E[i]
            if len(banned) < k:
                for b in banned:
                    score[b] = -9.0
            out[i] = int(score.argmax())
        return [dict(s, speaker=out[i]) for i, s in enumerate(segs)], True

    def diarize(self, audio, speakers=None, prog=None):
        prog = prog or Progress()
        stream = None
        if speakers:
            prog.begin(PLAN_GIVEN)
            n, fallback, method = speakers, None, f"sherpa-titanet (count given: {speakers})"
        else:
            prog.begin(PLAN_COUNT)
            n, fallback, counts, stream = self.count_speakers(audio, prog)
            method = "counts " + ", ".join(f"{k}={v}" for k, v in counts.items()) + f" -> {n}; sherpa-titanet split"
        prog.speakers = n
        if n == 0:
            return 0, [], "no speech"
        if n == 1 and fallback is not None:
            return 1, fallback, "nemotron (1 speaker)"
        prog.enter("split")

        def on_chunk(done, total):
            prog.update(done / max(total, 1))
            return 0

        segs = [{"start": r.start, "end": r.end, "speaker": r.speaker} for r in self.splitter(n).process(audio, callback=on_chunk).sort_by_start_time()]
        if not segs and fallback:  # too short for the segmentation model
            return n, fallback, "nemotron (audio too short to split)"
        prog.enter("recluster")
        k = len({s["speaker"] for s in segs})
        known = self.match_known(audio, segs)
        names = sorted(set(known.values()))
        rest = [s for i, s in enumerate(segs) if i not in known]
        k_rest = max(1, k - len(names))
        if not rest:
            pass
        elif k_rest == 1:
            rest = [dict(s, speaker=0) for s in rest]
        else:
            rest, done = self.recluster(audio, rest, k_rest, prog.update)
            if done:
                method += " + per-segment recluster"
        if names:
            method += " + known voices: " + ", ".join(names)
        # known voices get their own speaker numbers after the others', and a name
        top = max((s["speaker"] for s in rest), default=-1) + 1
        segs = sorted(rest + [dict(segs[i], speaker=top + names.index(n), name=n) for i, n in known.items()], key=lambda s: s["start"])
        if stream:
            segs, added = add_overlaps(segs, stream, len(audio) / 16000)
            if added:
                method += f" + {added:.1f}s overlap from nemotron-stream"
        return len({s["speaker"] for s in segs}), segs, method


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the caller gave up waiting (a progress poll while the models hold the CPU): nothing to do

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            return self.reply(200, {"ok": True, "max_speakers": MAX_SPEAKERS})
        if path == "/progress":
            job = parse_qs(urlparse(self.path).query).get("job", [""])[0]
            prog = JOBS.get(job)
            return self.reply(200, prog.as_dict()) if prog else self.reply(404, {"error": "unknown job"})
        if path == "/":
            # opened in a browser: this is an internal service, point to the real page
            page = (
                "<!DOCTYPE html><meta charset='utf-8'><title>uz-stt diarizer</title>"
                "<body style='font:16px system-ui;max-width:600px;margin:60px auto;line-height:1.6'>"
                "<h2>Diarizer ishlayapti ✓</h2><p>Bu ichki xizmat (gapiruvchilarni ajratish), sahifasi yo'q. "
                "Uni 8080 dagi server ishlatadi.</p><p>Sinash uchun oching: "
                "<a href='http://127.0.0.1:8080'>http://127.0.0.1:8080</a> → "
                "<b>Gapiruvchilarni ajratish</b> katakchasini belgilang → fayl yuklang.</p></body>"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            return self.wfile.write(page)
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/diarize":
            return self.reply(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > MAX_BYTES or n % 4:
            return self.reply(400, {"error": "body must be 16 kHz mono f32le PCM, at most one hour"})
        audio = np.frombuffer(self.rfile.read(n), dtype="<f4").astype(np.float32)
        q = parse_qs(url.query)
        speakers = None
        if "speakers" in q and q["speakers"][0] not in ("", "auto", "0"):
            speakers = max(1, min(MAX_SPEAKERS, int(q["speakers"][0])))
        job = q.get("job", [""])[0]
        prog = Progress()
        if job:
            for k in [k for k, p in JOBS.items() if time.time() - p.started > 3600]:
                JOBS.pop(k, None)  # forget jobs older than an hour
            JOBS[job] = prog
        t = time.perf_counter()
        try:
            with LOCK:
                count, segs, method = DIARIZER.diarize(audio, speakers, prog)
        finally:
            prog.enter("done")
        el = time.perf_counter() - t
        pitch = pitch_by_speaker(audio, segs)
        print(f"diarized {len(audio) / 16000:.1f}s in {el:.2f}s: {count} speakers ({method}); pitch {pitch}", flush=True)
        self.reply(200, {"speakers": count, "method": method, "segments": segs, "pitch": pitch, "seconds": el})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    DIARIZER = Diarizer()
    host, port = os.environ.get("DIARIZER_HOST", "127.0.0.1"), int(os.environ.get("DIARIZER_PORT", "8081"))
    print(f"listening on http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
