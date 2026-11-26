//! Verify reference vectors, then benchmark single-threaded M108 encoding.
use bde_core::processing::ByteBpe;
use std::{env, fs, hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    assert_eq!(
        args.len(),
        4,
        "usage: tokenizer_bench ARTIFACT VECTORS ROUNDS"
    );
    let tokenizer = ByteBpe::from_bytes(&fs::read(&args[1])?)?;
    let fixtures: Vec<(String, Vec<u32>, String)> = serde_json::from_slice(&fs::read(&args[2])?)?;
    for (index, (text, ids, decoded)) in fixtures.iter().enumerate() {
        assert_eq!(&tokenizer.encode(text), ids, "encoding fixture {index}");
        assert_eq!(tokenizer.decode(ids)?, *text, "decoding fixture {index}");
        let marked: Vec<_> = [0, 1, 2]
            .into_iter()
            .chain(ids.iter().copied())
            .chain([1])
            .collect();
        assert_eq!(
            tokenizer.decode(&marked)?,
            *decoded,
            "reserved IDs, fixture {index}"
        );
    }
    println!("{} parity vectors passed", fixtures.len());
    let rounds: usize = args[3].parse()?;
    let bytes = fixtures
        .iter()
        .map(|(text, _, _)| text.len())
        .sum::<usize>()
        * rounds;
    let mut tokens = 0;
    let start = Instant::now();
    for _ in 0..rounds {
        for (text, _, _) in &fixtures {
            tokens += black_box(tokenizer.encode(black_box(text))).len();
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{bytes} bytes, {tokens} tokens, {elapsed:.3} s, {:.2} MiB/s, {:.2} M tokens/s",
        bytes as f64 / 1048576.0 / elapsed,
        tokens as f64 / 1e6 / elapsed
    );
    if let Ok(status) = fs::read_to_string("/proc/self/status")
        && let Some(peak) = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
    {
        println!("Peak process RSS: {}", peak.trim());
    }
    Ok(())
}
