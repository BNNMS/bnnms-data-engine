//! Compare restricted next-token scoring with autoregressive decoding.
use bde_core::{
    config::WorkerConfig,
    inference::{Backend, Generation, LabelOutput, ModelOptions, Precision, Transformers},
};
use serde_json::json;
use std::{error::Error, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or("usage: label_bench MODEL PYTHON DEVICE")?;
    let python = args.next().ok_or("provide Python interpreter")?;
    let mut options = ModelOptions::new(model);
    options.device = args.next().ok_or("provide device")?;
    options.precision = if options.device == "cpu" {
        Precision::Float32
    } else {
        Precision::Bfloat16
    };
    options.cpu_threads = 4;
    options.host_budget_bytes = 20 << 30;
    if options.device != "cpu" {
        options.gpu_budget_bytes = 14 << 30;
    }
    let mut backend = Transformers::new(WorkerConfig {
        python: python.into(),
        timeout_ms: 300_000,
    });
    println!("{}", json!({"loaded": backend.load(&options)?}));
    let prompts: Vec<_> = (0..4).map(|index| format!(
        "Assess whether observation {index} is coherent. Use 1 for poor, 2 for mixed, 3 for clear. {}\nScore:",
        "The trail crosses moss, granite and a shallow stream. The notebook records the weather. ".repeat(16)
    )).collect();
    let labels = ["1".to_owned(), "2".into(), "3".into()];
    for size in [1, 4] {
        for limit in [0, 1, 16] {
            for trial in 0..4 {
                let start = Instant::now();
                let (memory, outputs, forwards) = if limit == 0 {
                    let batch = backend.label_logits(&prompts[..size], &labels)?;
                    if batch.outputs.iter().any(|output| !matches!(output, LabelOutput::Logits(logits) if logits.len() == labels.len())) {
                        return Err(format!("fixture labels failed: {:?}", batch.outputs).into());
                    }
                    (
                        batch.memory,
                        batch.outputs.len() as u32,
                        Some(batch.forwards),
                    )
                } else {
                    let batch = backend.generate(&Generation {
                        prompts: &prompts[..size],
                        max_new_tokens: limit,
                        temperature: 0.0,
                        top_p: 1.0,
                    })?;
                    (
                        batch.memory,
                        batch
                            .outputs
                            .iter()
                            .map(|record| record.generated_tokens)
                            .sum(),
                        None,
                    )
                };
                if trial > 0 {
                    println!(
                        "{}",
                        json!({"batch": size, "generation_limit": limit, "trial": trial,
                        "seconds": start.elapsed().as_secs_f64(), "outputs": outputs, "forwards": forwards,
                        "memory": memory})
                    );
                }
            }
        }
    }
    backend.shutdown()?;
    Ok(())
}
