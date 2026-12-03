//! Local Uzbek speech-to-text HTTP server.
//!
//!   GET  /                 test page (upload a file or record from the microphone)
//!   GET  /health           {"ok":true,"languages":[...]}
//!   POST /api/transcribe   body = raw audio bytes (ogg/opus, mp3, m4a, webm, wav...), ?beam=1..8
//!                          ?lang=uz-Latn (default) | uz-Cyrl | uz-Latin-Russian | en
//!                          ?diarize=1 [&speakers=N]: also who said what (needs diarizer/service.py running)
//!   POST /api/jobs         the same, in the background: answers {"id"} at once (the test page uses this)
//!   GET  /api/jobs/{id}    {"status":"running","stage":"transcribe","asr_progress":0.4,"diarize_progress":{...}}
//!                          then {"status":"done","result":{...}} or {"status":"error","error":"..."}
//!   GET  /ws/stream        WebSocket, live text: send binary frames of 16 kHz mono f32 little-endian PCM, then the
//!                          text "stop"; receive JSON {"type":"partial"|"commit"|"done"|"error",...}. ?lang= ?beam=
//!
//! A stereo upload whose two channels hold the two sides of a call (a call recorder's "stereo" mode) is worked on
//! channel by channel: each side is transcribed and diarized on its own, words leaking in from the other side are
//! dropped, and the utterances carry "channel": 0 | 1. Any other upload is mixed to mono.
//!
//! Env: PORT (8080), HOST (127.0.0.1), THREADS (4), CONCURRENCY (1), MAX_STREAMS (4), MODELS_DIR (models),
//!      DIARIZER_URL (http://127.0.0.1:8081)

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Semaphore;

use uz_stt::{Audio, Engine, LiveEvent, SpeakerSegment, Word, build_utterances, decode_channels, drop_crosstalk, label_words, own_side_spans, snap_to_sentences};

const MAX_UPLOAD: usize = 50 * 1024 * 1024;
/// A live stream ends by itself after this much audio.
const MAX_STREAM_SEC: usize = 15 * 60;

struct App {
    engine: Engine,
    http: reqwest::Client,
    diarizer_url: String,
    slots: Semaphore,
    streams: Arc<Semaphore>,
    counter: AtomicU64,
    jobs: Mutex<HashMap<String, Job>>,
}

/// A background transcription, as GET /api/jobs/{id} reports it.
#[derive(Serialize, Clone)]
struct Job {
    /// queued | running | done | error
    status: &'static str,
    /// queued | decode | transcribe | finish | done
    stage: &'static str,
    asr_progress: f32,
    diarize: bool,
    /// 2 for a stereo call worked on channel by channel, else 1.
    channels: u8,
    /// The channel the diarizer works on now (stereo).
    dia_channel: u8,
    duration_sec: f32,
    elapsed_sec: f32,
    /// The text as soon as transcription is done, before the speakers are known.
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip)]
    created: Instant,
}

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[tokio::main]
async fn main() {
    let host: String = env("HOST", "127.0.0.1".to_string());
    let port: u16 = env("PORT", 8080);
    let threads: usize = env("THREADS", 4);
    let concurrency: usize = env("CONCURRENCY", 1);
    let max_streams: usize = env("MAX_STREAMS", 4);
    let models_dir: PathBuf = env("MODELS_DIR", PathBuf::from("models"));

    let t = std::time::Instant::now();
    let engine = Engine::load(&models_dir, threads).unwrap_or_else(|e| panic!("failed to load models: {e}"));
    println!("model loaded in {:.2}s, languages {:?}, threads {threads}, concurrency {concurrency}", t.elapsed().as_secs_f32(), engine.langs());

    let diarizer_url: String = env("DIARIZER_URL", "http://127.0.0.1:8081".to_string());
    let app = Arc::new(App {
        engine,
        http: reqwest::Client::builder().timeout(std::time::Duration::from_secs(3600)).build().expect("http client"),
        diarizer_url,
        slots: Semaphore::new(concurrency.max(1)),
        streams: Arc::new(Semaphore::new(max_streams.max(1))),
        counter: AtomicU64::new(0),
        jobs: Mutex::new(HashMap::new()),
    });

    let router = Router::new()
        .route("/", get(|| async { Html(include_str!("../static/index.html")) }))
        .route("/health", get(health))
        .route("/api/transcribe", post(transcribe))
        .route("/api/jobs", post(create_job))
        .route("/api/jobs/{id}", get(job_status))
        .route("/ws/stream", get(stream))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(app);

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| panic!("cannot bind {addr}: {e}"));
    println!("listening on http://{addr}");
    axum::serve(listener, router).await.unwrap();
}

async fn health(State(app): State<Arc<App>>) -> Json<serde_json::Value> {
    Json(json!({ "ok": true, "languages": app.engine.langs() }))
}

#[derive(Deserialize)]
struct Params {
    beam: Option<usize>,
    lang: Option<String>,
    diarize: Option<String>,
    speakers: Option<String>,
}

#[derive(Deserialize)]
struct Diarization {
    speakers: u32,
    method: String,
    segments: Vec<SpeakerSegment>,
    /// Each speaker's median voice pitch in Hz, by the diarizer's speaker number.
    #[serde(default)]
    pitch: HashMap<String, f32>,
    seconds: f32,
}

/// A voice pitch under this is taken as a man's (on real calls: men 130-157 Hz, women 186-262 Hz).
const MALE_BELOW_HZ: f32 = 170.0;

/// Ask the diarizer sidecar who speaks when. `job`: an id it reports progress under (GET /progress?job=).
async fn diarize(app: &App, pcm: &[f32], speakers: Option<u32>, job: Option<&str>) -> Result<Diarization, String> {
    let mut url = format!("{}/diarize?", app.diarizer_url.trim_end_matches('/'));
    if let Some(n) = speakers {
        url.push_str(&format!("speakers={n}&"));
    }
    if let Some(j) = job {
        url.push_str(&format!("job={j}"));
    }
    let body: Vec<u8> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
    let res = app.http.post(&url).body(body).send().await.map_err(|e| {
        format!("diarizer not reachable at {}: start it with `diarizer/.venv/bin/python diarizer/service.py`, setup in ORNATISH.md ({e})", app.diarizer_url)
    })?;
    if !res.status().is_success() {
        return Err(format!("diarizer error {}: {}", res.status(), res.text().await.unwrap_or_default()));
    }
    res.json::<Diarization>().await.map_err(|e| format!("diarizer reply: {e}"))
}

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

struct Opts {
    lang: String,
    beam: usize,
    diarize: bool,
    speakers: Option<u32>,
}

/// Check the parameters and keep the upload in a temp file (ffmpeg needs a seekable input for some containers).
async fn prepare(app: &App, p: Params, body: &Bytes) -> Result<(Opts, PathBuf), Response> {
    if body.is_empty() {
        return Err(error(StatusCode::BAD_REQUEST, "empty body: send the audio file bytes"));
    }
    let beam = p.beam.unwrap_or(tinyasr_default_beam()).clamp(1, 8);
    let lang = p.lang.unwrap_or_else(|| "uz-Latn".to_string());
    if !app.engine.langs().iter().any(|l| l.eq_ignore_ascii_case(&lang)) {
        return Err(error(StatusCode::BAD_REQUEST, format!("unknown lang {lang:?}; the model has {:?}", app.engine.langs())));
    }
    let diarize = matches!(p.diarize.as_deref(), Some("1" | "true" | "on" | "yes"));
    let speakers: Option<u32> = p.speakers.as_deref().and_then(|v| v.parse().ok()).filter(|&n| n > 0);
    let n = app.counter.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("uz-stt-{}-{n}.bin", std::process::id()));
    tokio::fs::write(&tmp, body).await.map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, format!("temp file: {e}")))?;
    Ok((Opts { lang, beam, diarize, speakers }, tmp))
}

/// Update a job's state, if this run has one.
fn set_job(app: &App, job: Option<&str>, f: impl FnOnce(&mut Job)) {
    if let Some(id) = job {
        if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
            f(j);
        }
    }
}

/// Decode, then transcribe and diarize at the same time; the JSON answer. Progress goes to `job` when given.
async fn run(app: Arc<App>, opts: Opts, tmp: PathBuf, job: Option<String>) -> Result<serde_json::Value, (StatusCode, String)> {
    let job = job.as_deref();
    // The slot covers decoding and transcription only (the CPU-heavy part here). Diarization waits in the
    // sidecar's own queue, so a long diarization never holds back the next file's text.
    let permit = app.slots.acquire().await.expect("semaphore closed");
    set_job(&app, job, |j| {
        j.status = "running";
        j.stage = "decode";
    });
    let tmp2 = tmp.clone();
    let decoded = tokio::task::spawn_blocking(move || decode_channels(&tmp2)).await;
    let _ = tokio::fs::remove_file(&tmp).await;
    let audio = match decoded {
        Ok(Ok(a)) if !a.is_empty() => a,
        Ok(Ok(_)) => return Err((StatusCode::UNPROCESSABLE_ENTITY, "no audio found in the file".into())),
        Ok(Err(e)) => return Err((StatusCode::UNPROCESSABLE_ENTITY, e)),
        Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, format!("worker failed: {e}"))),
    };
    let chans: Arc<Vec<Vec<f32>>> = Arc::new(match audio {
        Audio::Mono(x) => vec![x],
        Audio::Stereo([l, r]) => vec![l, r],
    });
    let nch = chans.len();
    set_job(&app, job, |j| {
        j.stage = "transcribe";
        j.duration_sec = chans[0].len() as f32 / 16000.0;
        j.channels = nch as u8;
    });

    // every channel in turn, on one blocking thread
    let (app2, chans2, job2, lang) = (app.clone(), chans.clone(), job.map(str::to_string), opts.lang.clone());
    let (app2b, job2b) = (app.clone(), job2.clone());
    let asr = async move {
        let t = tokio::task::spawn_blocking(move || {
            (0..chans2.len())
                .map(|c| {
                    app2.engine.transcribe_with_progress(&chans2[c], &[lang.as_str()], opts.beam, |f| {
                        set_job(&app2, job2.as_deref(), |j| j.asr_progress = (c as f32 + f) / chans2.len() as f32)
                    })
                })
                .collect::<Vec<_>>()
        })
        .await;
        drop(permit);
        if let Ok(ts) = &t {
            let text = if ts.len() == 1 {
                ts[0].text.clone()
            } else {
                ts.iter().enumerate().map(|(c, t)| format!("[{}-kanal] {}", c + 1, t.text)).collect::<Vec<_>>().join("\n\n")
            };
            set_job(&app2b, job2b.as_deref(), |j| j.text = Some(text));
        }
        t
    };
    let dia = async {
        if !opts.diarize {
            return None;
        }
        let mut all = Vec::new();
        for c in 0..nch {
            set_job(&app, job, |j| j.dia_channel = c as u8);
            let key = job.map(|id| if nch > 1 { format!("{id}-{c}") } else { id.to_string() });
            // a given count is for the whole call: with one side per channel each side is counted on its own
            let speakers = if nch > 1 { None } else { opts.speakers };
            match diarize(&app, &chans[c], speakers, key.as_deref()).await {
                Ok(d) => all.push(d),
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(all))
    };
    let (asr, dia) = tokio::join!(asr, dia);
    let ts = asr.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("worker failed: {e}")))?;
    let dia = match dia {
        None => None,
        Some(Err(e)) => return Err((StatusCode::SERVICE_UNAVAILABLE, e)),
        Some(Ok(d)) => Some(d),
    };
    for (c, t) in ts.iter().enumerate() {
        println!("transcribed {:.1}s audio (channel {}/{nch}) in {:.2}s (rtf {:.3}): {}", t.duration_sec, c + 1, t.processing_sec, t.rtf, t.text);
    }

    let mut out = serde_json::to_value(&ts[0]).unwrap_or_default();
    if nch == 1 && dia.is_none() {
        return Ok(out); // plain transcription
    }

    // Words of all channels, one channel after the other, each with the speaker it belongs to: the diarizer's
    // number, plus 1000 per channel so the two sides never share one.
    let mut words: Vec<Word> = Vec::new();
    let mut label: Vec<u32> = Vec::new();
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut pitch: HashMap<u32, f32> = HashMap::new();
    for (c, t) in ts.iter().enumerate() {
        let base = 1000 * c as u32;
        let mut ws = t.words.clone();
        if nch > 1 {
            ws = drop_crosstalk(ws, &chans[c], &chans[1 - c]);
            for w in &mut ws {
                w.channel = Some(c as u8);
            }
        }
        let mut l = match &dia {
            Some(d) => label_words(&ws, &d[c].segments),
            None => vec![0; ws.len()],
        };
        if dia.is_some() {
            snap_to_sentences(&ws, &mut l);
        }
        if let Some(d) = &dia {
            for s in &d[c].segments {
                if let Some(n) = &s.name {
                    names.insert(base + s.speaker, n.clone());
                }
            }
            for (k, &f) in &d[c].pitch {
                if let Ok(k) = k.parse::<u32>() {
                    pitch.insert(base + k, f);
                }
            }
        }
        label.extend(l.into_iter().map(|x| base + x));
        words.extend(ws);
    }
    let (utterances, order) = build_utterances(&words, &label, &names);
    let speakers_info: Vec<serde_json::Value> = order
        .iter()
        .enumerate()
        .map(|(k, raw)| {
            let f0 = pitch.get(raw).copied();
            json!({
                "speaker": k + 1,
                "name": names.get(raw),
                "channel": (nch > 1).then_some(raw / 1000),
                "pitch_hz": f0,
                "gender": f0.map(|f| if f < MALE_BELOW_HZ { "male" } else { "female" }),
            })
        })
        .collect();
    if nch > 1 {
        out["text"] = json!(utterances.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" "));
        out["words"] = json!(words);
        out["processing_sec"] = json!(ts.iter().map(|t| t.processing_sec).sum::<f32>());
    }
    // When each person's voice is heard, from the diarizer (not from the words: a word goes to one person only, so
    // two people talking at once shows only here). People the words never reached are left out.
    let number: HashMap<u32, usize> = order.iter().enumerate().map(|(k, &raw)| (raw, k + 1)).collect();
    let mut speech: Vec<(f32, f32, usize)> = Vec::new();
    if let Some(d) = &dia {
        for (c, dc) in d.iter().enumerate() {
            for sg in &dc.segments {
                let Some(&n) = number.get(&(1000 * c as u32 + sg.speaker)) else { continue };
                if nch > 1 {
                    speech.extend(own_side_spans(&chans[c], &chans[1 - c], sg.start, sg.end).into_iter().map(|(a, b)| (a, b, n)));
                } else {
                    speech.push((sg.start, sg.end, n));
                }
            }
        }
    }
    speech.sort_by(|a, b| a.0.total_cmp(&b.0));
    if dia.is_some() {
        out["speech"] = json!(speech.iter().map(|&(a, b, n)| json!({ "speaker": n, "start": a, "end": b })).collect::<Vec<_>>());
    }
    out["channels"] = json!(nch);
    out["speakers"] = json!(order.len());
    out["speakers_info"] = json!(speakers_info);
    out["utterances"] = json!(utterances);
    if let Some(d) = &dia {
        let method = d.iter().map(|x| x.method.as_str()).collect::<Vec<_>>().join(" | ");
        let seconds: f32 = d.iter().map(|x| x.seconds).sum();
        println!("diarized: {} speakers ({method}) in {seconds:.2}s", order.len());
        out["diarization"] = json!({ "method": method, "speakers_found": d.iter().map(|x| x.speakers).sum::<u32>(), "seconds": seconds });
    }
    Ok(out)
}

async fn transcribe(State(app): State<Arc<App>>, Query(p): Query<Params>, body: Bytes) -> Response {
    let (opts, tmp) = match prepare(&app, p, &body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    match run(app, opts, tmp, None).await {
        Ok(out) => Json(out).into_response(),
        Err((code, e)) => error(code, e),
    }
}

async fn create_job(State(app): State<Arc<App>>, Query(p): Query<Params>, body: Bytes) -> Response {
    let (opts, tmp) = match prepare(&app, p, &body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let id = format!("{:x}{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0), app.counter.fetch_add(1, Ordering::Relaxed));
    {
        let mut jobs = app.jobs.lock().unwrap();
        jobs.retain(|_, j| j.created.elapsed().as_secs() < 3600); // forget jobs older than an hour
        jobs.insert(
            id.clone(),
            Job {
                status: "queued",
                stage: "queued",
                asr_progress: 0.0,
                diarize: opts.diarize,
                channels: 1,
                dia_channel: 0,
                duration_sec: 0.0,
                elapsed_sec: 0.0,
                text: None,
                result: None,
                error: None,
                created: Instant::now(),
            },
        );
    }
    let (app2, id2) = (app.clone(), id.clone());
    tokio::spawn(async move {
        let res = run(app2.clone(), opts, tmp, Some(id2.clone())).await;
        set_job(&app2, Some(&id2), |j| {
            j.stage = "done";
            match res {
                Ok(out) => {
                    j.status = "done";
                    j.asr_progress = 1.0;
                    j.result = Some(out);
                }
                Err((_, e)) => {
                    j.status = "error";
                    j.error = Some(e);
                }
            }
        });
    });
    Json(json!({ "id": id })).into_response()
}

async fn job_status(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    let Some(mut job) = app.jobs.lock().unwrap().get(&id).cloned() else {
        return error(StatusCode::NOT_FOUND, "unknown job");
    };
    job.elapsed_sec = job.created.elapsed().as_secs_f32();
    let mut out = serde_json::to_value(&job).unwrap_or_default();
    if job.diarize && job.status == "running" {
        // the diarizer's own stages, asked live (it may still be busy with an earlier job: "queued")
        let key = if job.channels > 1 { format!("{id}-{}", job.dia_channel) } else { id.clone() };
        let url = format!("{}/progress?job={key}", app.diarizer_url.trim_end_matches('/'));
        // the sidecar may answer slowly while its models hold the CPU
        if let Ok(r) = app.http.get(&url).timeout(std::time::Duration::from_secs(5)).send().await {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                out["diarize_progress"] = v;
            }
        }
    }
    Json(out).into_response()
}

fn tinyasr_default_beam() -> usize {
    4
}

async fn stream(ws: WebSocketUpgrade, State(app): State<Arc<App>>, Query(p): Query<Params>) -> Response {
    let beam = p.beam.unwrap_or(tinyasr_default_beam()).clamp(1, 8);
    let lang = p.lang.unwrap_or_else(|| "uz-Latn".to_string());
    if !app.engine.langs().iter().any(|l| l.eq_ignore_ascii_case(&lang)) {
        return error(StatusCode::BAD_REQUEST, format!("unknown lang {lang:?}; the model has {:?}", app.engine.langs()));
    }
    ws.on_upgrade(move |socket| live(socket, app, lang, beam))
}

/// One live session: audio frames in, JSON events out. The recognizer runs on its own blocking thread (its session
/// is not Send), fed through a channel.
async fn live(socket: WebSocket, app: Arc<App>, lang: String, beam: usize) {
    let (mut tx_ws, mut rx_ws) = socket.split();
    let Ok(permit) = app.streams.clone().try_acquire_owned() else {
        let _ = tx_ws.send(Message::Text(json!({"type": "error", "message": "too many live streams, try again later"}).to_string().into())).await;
        return;
    };

    let (audio_tx, audio_rx) = std::sync::mpsc::channel::<Option<Vec<f32>>>();
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<LiveEvent>();

    let app2 = app.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut session = app2.engine.live(&lang, beam);
        let mut heard = 0usize;
        // Ends on Some(None) ("stop"), on a closed socket (Err) or at the length cap.
        while let Ok(Some(pcm)) = audio_rx.recv() {
            heard += pcm.len();
            for e in session.push(&pcm) {
                let _ = ev_tx.send(e);
            }
            if heard >= MAX_STREAM_SEC * 16_000 {
                break;
            }
        }
        for e in session.finish() {
            let _ = ev_tx.send(e);
        }
    });

    let sender = tokio::spawn(async move {
        while let Some(e) = ev_rx.recv().await {
            let text = serde_json::to_string(&e).unwrap_or_default();
            if tx_ws.send(Message::Text(text.into())).await.is_err() {
                return;
            }
        }
        // the worker dropped its sender: everything is final
        let _ = tx_ws.send(Message::Text(json!({"type": "done"}).to_string().into())).await;
        let _ = tx_ws.close().await;
    });

    let mut leftover: Vec<u8> = Vec::new();
    while let Some(Ok(msg)) = rx_ws.next().await {
        match msg {
            Message::Binary(bytes) => {
                // f32 little-endian; a frame may split a sample, keep the remainder for the next one
                leftover.extend_from_slice(&bytes);
                let n = leftover.len() / 4 * 4;
                let pcm: Vec<f32> = leftover[..n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                leftover.drain(..n);
                if audio_tx.send(Some(pcm)).is_err() {
                    break; // the worker stopped (length cap)
                }
            }
            Message::Text(t) if t.trim() == "stop" => break,
            Message::Close(_) => break,
            _ => {}
        }
    }
    let _ = audio_tx.send(None);
    let _ = worker.await;
    let _ = sender.await;
}
