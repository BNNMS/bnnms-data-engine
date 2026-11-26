//! Run the local teacher through the same API used by downstream consumers.
use bde_core::{
    config::WorkerConfig,
    inference::{Backend, Generation, ModelOptions, Precision, Transformers},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{error::Error, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or("usage: teacher_bench MODEL PYTHON [DEVICE] [REVISION]")?;
    let python = args.next().ok_or("provide Python interpreter")?;
    let mut options = ModelOptions::new(model);
    options.device = args.next().unwrap_or_else(|| "auto".into());
    options.revision = args.next();
    options.precision = if options.device == "cpu" {
        Precision::Float32
    } else {
        Precision::Bfloat16
    };
    if let Ok(precision) = std::env::var("BDE_BENCH_PRECISION") {
        options.precision = serde_json::from_value(json!(precision))?;
    }
    let max_new_tokens =
        std::env::var("BDE_BENCH_NEW_TOKENS").map_or(Ok(32), |value| value.parse())?;
    let max_batch = std::env::var("BDE_BENCH_MAX_BATCH").map_or(Ok(8), |value| value.parse())?;
    options.cpu_threads = 4;
    options.host_budget_bytes = 20 * (1 << 30);
    if options.device != "cpu" {
        options.gpu_budget_bytes = 14 * (1 << 30);
    }
    let mut backend = Transformers::new(WorkerConfig {
        python: python.into(),
        timeout_ms: 300_000,
    });
    println!("{}", json!({"inventory": backend.devices()?}));
    let start = Instant::now();
    println!(
        "{}",
        json!({"loaded": backend.load(&options)?, "rpc_seconds": start.elapsed().as_secs_f64()})
    );
    let prompts: Vec<_> = (0..8).map(|index| format!(
        "Write a brief factual description of observation {index} from a field journal. {}\nDescription:",
        "The trail crosses moss, granite and a shallow stream. The notebook records the weather and the direction of travel. ".repeat(24),
    )).collect();
    for size in [1, 2, 4, 8].into_iter().filter(|size| *size <= max_batch) {
        let generation = Generation {
            prompts: &prompts[..size],
            max_new_tokens,
            temperature: 0.0,
            top_p: 1.0,
        };
        backend.generate(&generation)?;
        for trial in 0..3 {
            let start = Instant::now();
            let batch = backend.generate(&generation)?;
            let elapsed = start.elapsed().as_secs_f64();
            let generated: u32 = batch
                .outputs
                .iter()
                .map(|output| output.generated_tokens)
                .sum();
            let input: u32 = batch.outputs.iter().map(|output| output.input_tokens).sum();
            println!(
                "{}",
                json!({"batch": size, "trial": trial, "rpc_seconds": elapsed,
                "worker_seconds": batch.seconds, "effective_batch": batch.effective_batch,
                    "output_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&batch.outputs)?)),
                "input_tokens": input, "generated_tokens": generated,
                "generated_tokens_per_second": generated as f64 / elapsed, "memory": batch.memory})
            );
        }
    }
    println!("{}", json!({"unloaded": backend.unload()?}));
    backend.shutdown()?;
    Ok(())
}
