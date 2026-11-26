use bde_core::{
    config::WorkerConfig,
    inference::{Backend, Error, Generation, LabelOutput, ModelOptions, Precision, Transformers},
    worker,
};

fn rejected(error: Error, expected: &str) {
    assert!(matches!(error, Error::Worker(worker::Error::Rejected { code }) if code == expected));
}

#[test]
fn unloaded_worker_rejects_generation_and_stays_available() {
    let mut backend = Transformers::new(WorkerConfig::default());
    let prompts = ["fixture".to_owned()];
    let request = Generation {
        prompts: &prompts,
        max_new_tokens: 2,
        temperature: 0.0,
        top_p: 1.0,
    };
    rejected(backend.generate(&request).unwrap_err(), "model_not_loaded");
    backend.memory().unwrap();
    backend.unload().unwrap();
    backend.shutdown().unwrap();
    rejected(backend.generate(&request).unwrap_err(), "model_not_loaded");
}

#[test]
#[ignore = "requires the optional Python inference dependencies and an offline CPU fixture"]
fn real_cpu_model_load_batch_and_reload() {
    let python = std::env::var_os("BDE_TEST_TEACHER_PYTHON").expect("set BDE_TEST_TEACHER_PYTHON");
    let model = std::env::var("BDE_TEST_TEACHER_MODEL").expect("set BDE_TEST_TEACHER_MODEL");
    let mut backend = Transformers::new(WorkerConfig {
        python: python.into(),
        timeout_ms: 120_000,
    });
    assert!(
        backend
            .devices()
            .unwrap()
            .devices
            .iter()
            .any(|device| device.id == "cpu")
    );
    let mut options = ModelOptions::new(model);
    options.device = "cpu".into();
    options.max_batch = 1;
    options.max_input_tokens = 32;
    options.precision = Precision::Float32;
    let metadata = backend.load(&options).unwrap();
    assert_eq!(metadata.device, "cpu");
    assert_eq!(metadata.precision, Precision::Float32);
    rejected(backend.load(&options).unwrap_err(), "model_already_loaded");

    let prompts = [
        "one token sequence".to_owned(),
        "longer second input sequence".to_owned(),
    ];
    let request = Generation {
        prompts: &prompts,
        max_new_tokens: 5,
        temperature: 0.0,
        top_p: 1.0,
    };
    let result = backend.generate(&request).unwrap();
    assert_eq!(result.effective_batch, 1);
    assert_eq!(result.attempts, 2);
    assert_eq!(result.outputs.len(), 2);
    assert!(result.outputs[0].input_tokens < result.outputs[1].input_tokens);
    assert!(
        result
            .outputs
            .iter()
            .all(|record| (1..=5).contains(&record.generated_tokens))
    );
    let labels = [" moss".to_owned(), " granite".to_owned()];
    let forward = backend
        .label_logits(&["Trail:".into(), "A longer trail:".into()], &labels)
        .unwrap();
    assert_eq!(forward.forwards, 2);
    assert!(forward.outputs.iter().all(|output| matches!(output, LabelOutput::Logits(values) if values.len() == 2 && values.iter().all(|value| value.is_finite()))));
    let incompatible = backend
        .label_logits(
            &["Trail:".into()],
            &[" two words".into(), " granite".into()],
        )
        .unwrap();
    assert!(
        matches!(&incompatible.outputs[0], LabelOutput::Error(code) if code == "incompatible_labels")
    );
    backend.unload().unwrap();
    rejected(backend.generate(&request).unwrap_err(), "model_not_loaded");
    backend.load(&options).unwrap();
    backend.shutdown().unwrap();
    rejected(backend.generate(&request).unwrap_err(), "model_not_loaded");
    backend.shutdown().unwrap();
}

#[test]
fn worker_policy_cpu_only() {
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/test_teacher.py");
    let output = std::process::Command::new("python3")
        .args(["-I", "-B"])
        .arg(script)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "requires the reference ROCm environment, checkpoint and free VRAM"]
fn real_rocm_recovers_from_allocator_budget_failure() {
    let python = std::env::var_os("BDE_TEST_TEACHER_PYTHON").expect("set BDE_TEST_TEACHER_PYTHON");
    let model = std::env::var("BDE_TEST_TEACHER_MODEL").expect("set BDE_TEST_TEACHER_MODEL");
    let mut backend = Transformers::new(WorkerConfig {
        python: python.into(),
        timeout_ms: 120_000,
    });
    let mut options = ModelOptions::new(model);
    options.device = "rocm:0".into();
    options.precision = Precision::Bfloat16;
    options.gpu_budget_bytes = 128 * (1 << 20);
    rejected(backend.load(&options).unwrap_err(), "out_of_memory");
    options.gpu_budget_bytes = 14 * (1 << 30);
    let loaded = backend.load(&options).unwrap();
    assert_eq!(loaded.device, "rocm:0");
    let loaded_bytes = loaded.memory.device_allocated_bytes.unwrap();
    let unloaded = backend.unload().unwrap();
    assert!(unloaded.device_allocated_bytes.unwrap() < loaded_bytes);
    backend.shutdown().unwrap();
}
