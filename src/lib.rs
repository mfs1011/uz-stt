//! Thin wrapper around tinyasr: load the Uzbek model once, decode any audio with ffmpeg, transcribe.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

pub const SAMPLE_RATE: u32 = tinyasr::SAMPLE_RATE;

pub struct Engine {
    models: tinyasr::Models,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
    /// Written onto the previous word with no space (the model's own decision).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub join: bool,
    /// For a stereo recording with one side per channel: 0 = left, 1 = right.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<u8>,
}

#[derive(Serialize, Clone, Debug)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub language: String,
    pub duration_sec: f32,
    pub processing_sec: f32,
    /// processing time / audio time (lower is faster; 0.05 = 20x faster than real time)
    pub rtf: f32,
}

fn gunzip(path: &Path) -> Result<Vec<u8>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(f).read_to_end(&mut out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(out)
}

impl Engine {
    /// `models_dir` must contain `uz.tzf.gz` and `silero_vad.onnx.gz`.
    pub fn load(models_dir: &Path, threads: usize) -> Result<Engine, String> {
        let asr = gunzip(&models_dir.join("uz.tzf.gz"))?;
        let vad = gunzip(&models_dir.join("silero_vad.onnx.gz"))?;
        let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).map_err(|e| e.to_string())?;
        models.set_threads(threads);
        Ok(Engine { models })
    }

    pub fn langs(&self) -> Vec<&str> {
        self.models.langs()
    }

    /// `pcm`: 16 kHz mono f32. `langs`: the model's codes ("uz-Latn", "uz-Cyrl", "uz-Latin-Russian", "en"); one fixes
    /// the language, several make the model try each (that many times slower). `beam`: 1 = greedy (fastest), 4 = most
    /// accurate.
    pub fn transcribe(&self, pcm: &[f32], langs: &[&str], beam: usize) -> Transcript {
        self.transcribe_with_progress(pcm, langs, beam, |_| {})
    }

    /// As [`Engine::transcribe`], calling `progress(0..=1)` after every piece of the recording.
    pub fn transcribe_with_progress(&self, pcm: &[f32], langs: &[&str], beam: usize, mut progress: impl FnMut(f32)) -> Transcript {
        let t = std::time::Instant::now();
        let mut tr = tinyasr::Transcription::new(&self.models, pcm, langs, beam);
        let mut words = Vec::new();
        let mut text = String::new();
        progress(0.0);
        while let Some(piece) = tr.next() {
            progress((tr.position() / tr.duration().max(0.001)).min(1.0));
            for w in piece {
                let shown = to_standard_latin(&w.text);
                if !w.join && !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(&shown);
                words.push(Word { text: shown, start: w.start, end: w.end, join: w.join, channel: None });
            }
        }
        progress(1.0);
        let language = tr.lang().to_string();
        let processing_sec = t.elapsed().as_secs_f32();
        let duration_sec = pcm.len() as f32 / SAMPLE_RATE as f32;
        let rtf = if duration_sec > 0.0 { processing_sec / duration_sec } else { 0.0 };
        Transcript { text, words, language, duration_sec, processing_sec, rtf }
    }
}

/// A stretch of audio where one person speaks, as the diarizer reports it (its own speaker numbers).
#[derive(Deserialize, Clone, Debug)]
pub struct SpeakerSegment {
    pub start: f32,
    pub end: f32,
    pub speaker: u32,
    /// Set when the voice matched a known sample (diarizer/voices), e.g. "Robot".
    #[serde(default)]
    pub name: Option<String>,
}

/// Consecutive words of one person.
#[derive(Serialize, Clone, Debug)]
pub struct Utterance {
    /// 1, 2, 3... in the order people first speak; known voices come after everyone else.
    pub speaker: u32,
    /// The known voice's name, e.g. "Robot".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The channel it was heard on, for a stereo recording with one side per channel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<u8>,
    pub start: f32,
    pub end: f32,
    pub text: String,
    /// The utterance's words in the transcript's `words`: `[first, last + 1)`, for highlighting them during playback.
    pub word_range: [usize; 2],
}

/// The diarizer's speaker for every word: the segment covering the middle of the word (or the nearest one), with
/// one-word flips at turn boundaries smoothed away.
pub fn label_words(words: &[Word], segments: &[SpeakerSegment]) -> Vec<u32> {
    if segments.is_empty() {
        return vec![0; words.len()];
    }
    let mut label: Vec<u32> = words
        .iter()
        .map(|w| {
            let mid = (w.start + w.end) / 2.0;
            let dist = |s: &SpeakerSegment| if mid < s.start { s.start - mid } else if mid > s.end { mid - s.end } else { 0.0 };
            // inside a segment: distance 0; overlapping speech: the segment covering most of the word
            let cover = |s: &SpeakerSegment| (w.end.min(s.end) - w.start.max(s.start)).max(0.0);
            segments
                .iter()
                .min_by(|a, b| dist(a).total_cmp(&dist(b)).then(cover(b).total_cmp(&cover(a))))
                .map(|s| s.speaker)
                .unwrap_or(0)
        })
        .collect();
    for i in 1..label.len().saturating_sub(1) {
        let short = words[i].end - words[i].start < 0.6;
        if short && label[i - 1] == label[i + 1] && label[i] != label[i - 1] {
            label[i] = label[i - 1];
        }
    }
    label
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', '»', ')']).ends_with(['.', '?', '!', '…'])
}

/// How far a turn boundary may move, in words and seconds.
const SNAP_WORDS: usize = 4;
const SNAP_SEC: f32 = 2.5;
/// A sentence end before a gap counts as this many seconds of extra pause.
const SENTENCE_BONUS: f32 = 0.3;
/// A boundary moves only to a place this much (seconds) better than where it is.
const SNAP_MARGIN: f32 = 0.3;

/// Move each turn boundary to the best place nearby. The diarizer's boundary is often half a second early or late,
/// and the words there then go to the wrong person:
///   A "... yubordik,  [1.5 s]  demak buyurtmangiz" | B "kecha keldimi?"  -> "demak buyurtmangiz" goes to B
/// People take turns in pauses, mostly at the end of a sentence, so each gap within SNAP_WORDS words (SNAP_SEC) of
/// the boundary scores its length (at most 1.5 s, so a hold does not dominate) plus SENTENCE_BONUS after a sentence
/// end, and the boundary moves to the best one when that beats the current place by SNAP_MARGIN. A boundary already
/// at a sentence end stays: a short reply right after a question ("...shundaymi?" | "Shunday.") is the usual case
/// there. Each side keeps at least one word.
pub fn snap_to_sentences(words: &[Word], label: &mut [u32]) {
    let n = words.len();
    let score = |p: usize| (words[p].start - words[p - 1].end).min(1.5) + if ends_sentence(&words[p - 1].text) { SENTENCE_BONUS } else { 0.0 };
    let mut i = 1;
    while i < n {
        if label[i] == label[i - 1] || ends_sentence(&words[i - 1].text) {
            i += 1;
            continue;
        }
        let (a, b) = (label[i - 1], label[i]);
        let mut a0 = i - 1; // first word of A's run
        while a0 > 0 && label[a0 - 1] == a {
            a0 -= 1;
        }
        let mut b1 = i; // last word of B's run
        while b1 + 1 < n && label[b1 + 1] == b {
            b1 += 1;
        }
        let (mut best, mut best_score) = (i, score(i) + SNAP_MARGIN);
        for p in (a0 + 1).max(i.saturating_sub(SNAP_WORDS))..i {
            if words[i - 1].end - words[p].start <= SNAP_SEC && score(p) > best_score {
                (best, best_score) = (p, score(p));
            }
        }
        for p in i + 1..=b1.min(i + SNAP_WORDS) {
            if words[p - 1].end - words[i].start <= SNAP_SEC && score(p) > best_score {
                (best, best_score) = (p, score(p));
            }
        }
        if best < i {
            label[best..i].fill(b);
        } else if best > i {
            label[i..best].fill(a);
        }
        i = best.max(i) + 1;
    }
}

/// Group words into utterances. An utterance ends where the speaker changes and after a pause of over 2 s (a hold,
/// say, then shows as a gap). `words` may hold several channels, one after the other; an utterance never mixes
/// channels, and on a channel it also ends where the other channel speaks, so the utterances read in time order. People are numbered 1, 2, 3... in the order they first speak (all channels),
/// known voices (`names`) after the others. Also returns the labels in that order: person k is label `order[k - 1]`.
pub fn build_utterances(words: &[Word], label: &[u32], names: &std::collections::HashMap<u32, String>) -> (Vec<Utterance>, Vec<u32>) {
    let multi = words.iter().any(|w| w.channel.is_some_and(|c| c > 0));
    let mut out: Vec<Utterance> = Vec::new();
    for (i, (w, &l)) in words.iter().zip(label).enumerate() {
        let continues = out.last().is_some_and(|u| {
            let prev = &words[i - 1];
            u.speaker == l
                && prev.channel == w.channel
                && w.start - prev.end <= 2.0
                && (!multi || !words.iter().any(|o| o.channel != w.channel && o.start >= prev.end && o.start < w.start))
        });
        if continues {
            let u = out.last_mut().unwrap();
            if !w.join {
                u.text.push(' ');
            }
            u.text.push_str(&w.text);
            u.end = w.end;
            u.word_range[1] = i + 1;
        } else {
            out.push(Utterance { speaker: l, name: names.get(&l).cloned(), channel: w.channel, start: w.start, end: w.end, text: w.text.clone(), word_range: [i, i + 1] });
        }
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut order: Vec<u32> = Vec::new();
    for named in [false, true] {
        for u in &out {
            if !order.contains(&u.speaker) && u.name.is_some() == named {
                order.push(u.speaker);
            }
        }
    }
    for u in &mut out {
        u.speaker = order.iter().position(|&x| x == u.speaker).unwrap_or(0) as u32 + 1;
    }
    (out, order)
}

/// One channel: label the words, snap the turns to sentences, group into utterances.
pub fn assign_speakers(words: &[Word], segments: &[SpeakerSegment]) -> Vec<Utterance> {
    let mut label = label_words(words, segments);
    snap_to_sentences(words, &mut label);
    let names = segments.iter().filter_map(|s| s.name.clone().map(|n| (s.speaker, n))).collect();
    build_utterances(words, &label, &names).0
}

/// What a live session reports, ready to send to a client as JSON.
#[derive(Serialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum LiveEvent {
    /// Final words; they never change and come after all earlier ones.
    Commit { text: String, words: Vec<Word> },
    /// The words not final yet, replacing the previous partial: `open` is fairly sure, `tail` is the newest guess.
    Partial { open: String, tail: String },
}

/// A live (streaming) recognition: feed microphone audio as it arrives, get text back as it is recognized.
/// Not `Send`: create it on the thread that uses it.
pub struct Live<'m> {
    session: tinyasr::Session<'m>,
}

impl Engine {
    /// `lang`: one of the model's codes ("uz-Latn"...). `beam`: of the re-decodes (1 fastest, 4 most accurate).
    pub fn live(&self, lang: &str, beam: usize) -> Live<'_> {
        let start = std::time::Instant::now();
        let opt = tinyasr::Options {
            start_lang: lang.to_string(),
            clock: Some(Box::new(move || start.elapsed().as_secs_f64())),
            beam: beam.max(1),
            ..Default::default()
        };
        Live { session: tinyasr::Session::new(&self.models, &[lang], opt) }
    }
}

fn join_words(words: &[tinyasr::Word]) -> String {
    let mut text = String::new();
    for w in words {
        if !w.join && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&to_standard_latin(&w.text));
    }
    text
}

impl Live<'_> {
    /// 16 kHz mono audio, any length.
    pub fn push(&mut self, pcm: &[f32]) -> Vec<LiveEvent> {
        convert(self.session.push(pcm))
    }

    /// End of audio: the rest becomes final.
    pub fn finish(&mut self) -> Vec<LiveEvent> {
        convert(self.session.finish())
    }
}

fn convert(events: Vec<tinyasr::Event>) -> Vec<LiveEvent> {
    events
        .into_iter()
        .filter_map(|e| match e {
            tinyasr::Event::Commit(ws) => Some(LiveEvent::Commit {
                text: join_words(&ws),
                words: ws.iter().map(|w| Word { text: to_standard_latin(&w.text), start: w.start, end: w.end, join: w.join, channel: None }).collect(),
            }),
            tinyasr::Event::Partial { open, tail } => Some(LiveEvent::Partial { open: join_words(&open), tail: join_words(&tail) }),
            _ => None,
        })
        .collect()
}

/// The Uzbek model writes its Latin text compactly, one letter per sound: ş ç ö ğ for sh ch o' g'. Spell them out
/// the way people write Uzbek (ASCII apostrophe). Cyrillic and other text passes through unchanged.
pub fn to_standard_latin(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    let mut out = String::with_capacity(word.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        // an upper-case letter in an all-caps word ("ŞAHAR") gets both letters upper-case, else only the first ("Şahar")
        let caps_next = chars.get(i + 1).is_some_and(|n| n.is_uppercase());
        let pair = |first: &str, second: char| -> String {
            let second = if caps_next { second.to_ascii_uppercase() } else { second };
            format!("{first}{second}")
        };
        match c {
            'ş' => out.push_str("sh"),
            'ç' => out.push_str("ch"),
            'ö' => out.push_str("o'"),
            'ğ' => out.push_str("g'"),
            'Ş' => out.push_str(&pair("S", 'h')),
            'Ç' => out.push_str(&pair("C", 'h')),
            'Ö' => out.push_str("O'"),
            'Ğ' => out.push_str("G'"),
            'ʼ' => out.push('\''),
            c => out.push(c),
        }
    }
    out
}

/// Any audio/video file ffmpeg can read (ogg/opus from Telegram, mp3, m4a, webm, wav...) -> 16 kHz mono f32.
/// A recording as the server works on it: one mixed channel, or the two sides of a call on their own channels.
pub enum Audio {
    Mono(Vec<f32>),
    Stereo([Vec<f32>; 2]),
}

impl Audio {
    /// One channel, the two mixed when stereo.
    pub fn mixed(&self) -> Vec<f32> {
        match self {
            Audio::Mono(x) => x.clone(),
            Audio::Stereo([l, r]) => l.iter().zip(r).map(|(a, b)| (a + b) * 0.5).collect(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Audio::Mono(x) => x.len(),
            Audio::Stereo([l, _]) => l.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Decode to 16 kHz f32, keeping two channels apart when they carry different sides of a call (a call recorder's
/// "stereo" mode: caller left, agent right, or the other way). Anything else (one mix copied to both channels, a
/// stereo mix, one channel silent) is mixed to mono: there is nothing to gain from it. See [`separate_sides`].
pub fn decode_channels(path: &Path) -> Result<Audio, String> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-ar", "16000", "-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg not found or failed to start: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg could not decode the audio: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let x: Vec<f32> = out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let l: Vec<f32> = x.iter().step_by(2).copied().collect();
    let r: Vec<f32> = x.iter().skip(1).step_by(2).copied().collect();
    let separate = separate_sides(&l, &r);
    Ok(if separate { Audio::Stereo([l, r]) } else { Audio::Mono(l.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect()) })
}

/// Mean square of the samples.
pub fn energy(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32
}

/// Whether two channels hold two different sides of a call. Over every 0.5 s with sound, take how much louder the
/// left channel is than the right, in dB. Each side talking on its own channel makes that swing both ways: +20 dB
/// while one side talks, -20 dB while the other does (the leak of each side into the other channel, and a gain
/// difference between them, shift both alike). A copy of one mix stays near one value, and a stereo mix of one scene
/// within a few dB. So: two sides when the 10th and 90th percentiles are over 12 dB apart. (Correlation does not
/// work: with crosstalk and one loud side, two separate channels correlate at 0.7.)
pub fn separate_sides(l: &[f32], r: &[f32]) -> bool {
    let win = 8000;
    let e: Vec<(f32, f32)> = l.chunks(win).zip(r.chunks(win)).map(|(a, b)| (energy(a), energy(b))).collect();
    let peak = e.iter().map(|&(a, b)| a.max(b)).fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return false;
    }
    let mut diff: Vec<f32> = e
        .iter()
        .filter(|&&(a, b)| a.max(b) > peak * 1e-4) // sound: within 40 dB of the loudest stretch
        .map(|&(a, b)| 10.0 * ((a + 1e-12) / (b + 1e-12)).log10())
        .collect();
    if diff.len() < 10 {
        return false;
    }
    diff.sort_by(f32::total_cmp);
    diff[diff.len() * 9 / 10] - diff[diff.len() / 10] > 12.0
}

/// Drop the words of a stereo channel that are really the other side leaking in (echo, crosstalk): over the word's
/// time (widened by 0.25 s each way: word times are approximate), the other channel is at least 4x (6 dB) louder. A
/// word both sides say at once stays on both.
pub fn drop_crosstalk(words: Vec<Word>, own: &[f32], other: &[f32]) -> Vec<Word> {
    let span = |x: &[f32], w: &Word| {
        let a = (((w.start - 0.25).max(0.0) * 16000.0) as usize).min(x.len());
        let b = (((w.end + 0.25) * 16000.0) as usize).clamp(a, x.len());
        energy(&x[a..b])
    };
    words.into_iter().filter(|w| span(other, w) < 4.0 * span(own, w)).collect()
}

/// The parts of `[start, end)` where `own` is not just the other side leaking in (the same 6 dB rule as
/// [`drop_crosstalk`], over 0.1 s frames); gaps up to 0.3 s are bridged and pieces under 0.2 s dropped.
pub fn own_side_spans(own: &[f32], other: &[f32], start: f32, end: f32) -> Vec<(f32, f32)> {
    let frame = 0.1f32;
    let mut out: Vec<(f32, f32)> = Vec::new();
    let mut t = start;
    while t < end {
        let a = ((t * 16000.0) as usize).min(own.len());
        let b = (((t + frame).min(end) * 16000.0) as usize).clamp(a, own.len());
        if energy(&other[a.min(other.len())..b.min(other.len())]) < 4.0 * energy(&own[a..b]) {
            let e = (t + frame).min(end);
            match out.last_mut() {
                Some(last) if t - last.1 <= 0.3 => last.1 = e,
                _ => out.push((t, e)),
            }
        }
        t += frame;
    }
    out.retain(|(a, b)| b - a >= 0.2);
    out
}

pub fn decode_audio(path: &Path) -> Result<Vec<f32>, String> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg not found or failed to start: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg could not decode the audio: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Lowercase, unify the Uzbek apostrophes (o' g' and the tutuq belgisi), drop punctuation.
pub fn normalize(s: &str) -> Vec<String> {
    let s = s.to_lowercase();
    let s: String = s
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{02BB}' | '\u{02BC}' | '`' | '\u{00B4}' => '\'',
            c if c.is_alphanumeric() || c == '\'' => c,
            _ => ' ',
        })
        .collect();
    s.split_whitespace().map(|w| w.trim_matches('\'').to_string()).filter(|w| !w.is_empty()).collect()
}

/// Word edit distance (substitutions + deletions + insertions).
pub fn word_errors(reference: &[String], hypothesis: &[String]) -> usize {
    let mut prev: Vec<usize> = (0..=hypothesis.len()).collect();
    for (i, r) in reference.iter().enumerate() {
        let mut cur = vec![i + 1; hypothesis.len() + 1];
        for (j, h) in hypothesis.iter().enumerate() {
            let sub = prev[j] + usize::from(r != h);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[hypothesis.len()]
}
