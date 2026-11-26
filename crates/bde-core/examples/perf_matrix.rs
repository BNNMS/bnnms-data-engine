//! Reproduce PERF-003 with the production worker and synthetic prompts.
use bde_core::{
    config::WorkerConfig,
    inference::{Backend, Generation, LabelOutput, ModelOptions, Precision, Transformers},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{error::Error, time::Instant};

fn prompts(repeats: usize) -> Vec<String> {
    (0..8).map(|index| format!(
        "Write a brief factual description of observation {index} from a field journal. {}\nDescription:",
        "The trail crosses moss, granite and a shallow stream. The notebook records the weather and the direction of travel. ".repeat(repeats),
    )).collect()
}

fn request(prompts: &[String], limit: u32) -> Generation<'_> {
    Generation {
        prompts,
        max_new_tokens: limit,
        temperature: 0.0,
        top_p: 1.0,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or("usage: perf_matrix MODEL PYTHON REVISION [SUSTAIN_SECONDS]")?;
    let python = args.next().ok_or("provide Python interpreter")?;
    let mut options = ModelOptions::new(model);
    options.revision = Some(args.next().ok_or("provide pinned model revision")?);
    let sustain = args.next().map_or(Ok(60), |value| value.parse::<u64>())?;
    options.device = "rocm:0".into();
    options.precision = Precision::Bfloat16;
    options.cpu_threads = 4;
    options.host_budget_bytes = 20 << 30;
    options.gpu_budget_bytes = 14 << 30;
    let mut backend = Transformers::new(WorkerConfig {
        python: python.into(),
        timeout_ms: 300_000,
    });
    let inventory = backend.devices()?;
    assert_eq!(
        inventory
            .devices
            .iter()
            .filter(|device| device.id.starts_with("rocm:"))
            .count(),
        1
    );
    assert_eq!(inventory.blas_backend.as_deref(), Some("hipblaslt"));
    let loaded = backend.load(&options)?;
    assert_eq!(loaded.blas_backend.as_deref(), Some("hipblaslt"));
    assert_eq!(loaded.precision, Precision::Bfloat16);
    println!(
        "{}",
        json!({"inventory":inventory,"loaded":loaded,"options":options})
    );

    for (size, repeats, limit) in [
        (1, 5, 32),
        (1, 24, 1),
        (1, 24, 16),
        (1, 24, 32),
        (1, 24, 64),
        (1, 88, 32),
        (2, 24, 32),
        (4, 5, 32),
        (4, 24, 32),
        (4, 24, 128),
        (4, 88, 32),
        (8, 24, 32),
        (8, 88, 32),
    ] {
        let inputs = prompts(repeats);
        let generation = request(&inputs[..size], limit);
        backend.generate(&generation)?;
        for trial in 0..3 {
            measure_generation(&mut backend, &generation, repeats, trial, "generation")?;
        }
    }

    let labels = ["1".into(), "2".into(), "3".into()];
    for (size, repeats) in [(1, 5), (1, 24), (4, 24), (8, 24), (4, 88), (8, 88)] {
        let inputs = prompts(repeats);
        backend.label_logits(&inputs[..size], &labels)?;
        for trial in 0..3 {
            let start = Instant::now();
            let batch = backend.label_logits(&inputs[..size], &labels)?;
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(batch.outputs.len(), size);
            assert!(batch.outputs.iter().all(|value|matches!(value, LabelOutput::Logits(logits) if logits.len()==labels.len() && logits.iter().all(|value|value.is_finite()))));
            println!(
                "{}",
                json!({"kind":"score","batch":size,"repeats":repeats,"trial":trial,
                "seconds":seconds,"forwards":batch.forwards,"memory":batch.memory,"outputs":batch.outputs})
            );
        }
    }
    let inputs = prompts(120);
    let error = backend.generate(&request(&inputs[..1], 1)).unwrap_err();
    assert!(matches!(&error,
        bde_core::inference::Error::Worker(bde_core::worker::Error::Rejected{code}) if code=="input_token_limit"));
    println!("{}", json!({"expected_error":error.to_string()}));

    let inputs = prompts(24);
    let generation = request(&inputs[..4], 32);
    backend.generate(&generation)?;
    let start = Instant::now();
    let mut trial = 0;
    while start.elapsed().as_secs() < sustain {
        measure_generation(&mut backend, &generation, 24, trial, "sustain")?;
        trial += 1;
    }
    println!(
        "{}",
        json!({"sustained_wall_seconds":start.elapsed().as_secs_f64(),"requests":trial,
        "unloaded":backend.unload()?})
    );
    backend.shutdown()?;
    Ok(())
}

fn measure_generation(
    backend: &mut Transformers,
    generation: &Generation<'_>,
    repeats: usize,
    trial: u32,
    kind: &str,
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let batch = backend.generate(generation)?;
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(batch.outputs.len(), generation.prompts.len());
    let generated: u32 = batch
        .outputs
        .iter()
        .map(|value| value.generated_tokens)
        .sum();
    println!(
        "{}",
        json!({"kind":kind,"batch":generation.prompts.len(),"repeats":repeats,"limit":generation.max_new_tokens,
        "trial":trial,"seconds":seconds,"generated":generated,"tokens_per_second":generated as f64/seconds,
        "input_tokens":batch.outputs.iter().map(|value|value.input_tokens).collect::<Vec<_>>(),
        "attempts":batch.attempts,"effective_batch":batch.effective_batch,"memory":batch.memory,
        "output_sha256":format!("{:x}",Sha256::digest(serde_json::to_vec(&batch.outputs)?))})
    );
    Ok(())
}
