//! cargo run --release --bin bench -- [samples_dir] [beam]
//! Transcribes every .wav in the FLEURS sample folder and compares with dev.tsv: speed (RTF) and WER.

use std::collections::HashMap;
use std::path::PathBuf;

use uz_stt::{Engine, decode_audio, normalize, word_errors};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("samples/fleurs-uz"));
    let beam: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = std::env::var("THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let langs_s = std::env::var("LANGS").unwrap_or_else(|_| "uz-Latn".to_string());
    let langs: Vec<&str> = langs_s.split(',').map(str::trim).collect();

    // dev.tsv: id \t file \t raw text \t normalized text \t ...
    let tsv = std::fs::read_to_string(dir.join("dev.tsv")).expect("dev.tsv");
    let refs: HashMap<String, String> = tsv
        .lines()
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (c.len() > 2).then(|| (c[1].to_string(), c[2].to_string()))
        })
        .collect();

    let t = std::time::Instant::now();
    let engine = Engine::load(&PathBuf::from("models"), threads).expect("load models");
    eprintln!("model loaded in {:.2}s, languages {:?}, threads {threads}, beam {beam}, using {langs:?}\n", t.elapsed().as_secs_f32(), engine.langs());

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "wav")).collect();
    files.sort();

    let (mut audio, mut proc_, mut errs, mut words) = (0f32, 0f32, 0usize, 0usize);
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let pcm = decode_audio(f).expect("decode");
        let r = engine.transcribe(&pcm, &langs, beam);
        audio += r.duration_sec;
        proc_ += r.processing_sec;
        let reference = refs.get(&name).cloned().unwrap_or_default();
        let (rn, hn) = (normalize(&reference), normalize(&r.text));
        let e = word_errors(&rn, &hn);
        errs += e;
        words += rn.len();
        println!("── {name}  {:.1}s audio, {:.2}s ishlov, WER {:.1}%", r.duration_sec, r.processing_sec, 100.0 * e as f32 / rn.len().max(1) as f32);
        println!("   ASL:   {reference}");
        println!("   MODEL: {}\n", r.text);
    }
    println!("JAMI: {} fayl, {audio:.1}s audio, {proc_:.2}s ishlov", files.len());
    println!("Tezlik: RTF {:.3} (real vaqtdan {:.0}x tez)", proc_ / audio, audio / proc_);
    println!("WER: {:.2}% ({errs} xato / {words} so'z)", 100.0 * errs as f32 / words.max(1) as f32);
}
