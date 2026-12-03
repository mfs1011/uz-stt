//! Benchmark helper: speaker labels of words, without and with sentence snapping.
//! stdin: {"words": [{"text","start","end"}], "segments": [{"start","end","speaker"}]}
//! stdout: {"plain": [speaker per word], "snap": [speaker per word]}

use std::io::Read;

use serde::Deserialize;
use uz_stt::{SpeakerSegment, Word, label_words, snap_to_sentences};

#[derive(Deserialize)]
struct Input {
    words: Vec<Word>,
    segments: Vec<SpeakerSegment>,
}

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).expect("stdin");
    let inp: Input = serde_json::from_str(&s).expect("input JSON");
    let plain = label_words(&inp.words, &inp.segments);
    let mut snap = plain.clone();
    snap_to_sentences(&inp.words, &mut snap);
    println!("{}", serde_json::json!({ "plain": plain, "snap": snap }));
}
