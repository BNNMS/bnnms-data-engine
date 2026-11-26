//! Reusable configuration, diagnostics, and worker lifecycle for BDE frontends.
pub mod config;
pub mod hardware;
pub mod worker;

/// A frontend-independent diagnostic snapshot. Worker failure leaves host inventory available.
#[derive(Debug, serde::Serialize)]
pub struct Diagnostic {
    pub hardware: hardware::Inventory,
    pub worker_capabilities: Option<serde_json::Value>,
    pub worker_error: Option<String>,
}

pub fn doctor(config: &config::Config) -> Diagnostic {
    let hardware = hardware::discover(&config.data_dir);
    let mut worker = worker::Worker::new(config.worker.clone());
    let result = worker
        .health()
        .and_then(|()| worker.capabilities())
        .and_then(|capabilities| worker.shutdown().map(|()| capabilities));
    let (worker_capabilities, worker_error) = match result {
        Ok(capabilities) => (Some(capabilities), None),
        Err(error) => (None, Some(error.to_string())),
    };
    Diagnostic {
        hardware,
        worker_capabilities,
        worker_error,
    }
}
pub mod corpus;
pub mod dataset;
pub mod evaluation;
pub mod export;
pub mod generation;
pub mod inference;
pub mod processing;
