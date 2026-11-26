use bde_core::{
    config::{self, Overrides, WorkerConfig},
    hardware,
    worker::{Error, Worker},
};
use serde_json::json;
use std::fs;

#[test]
fn configuration_precedence_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.toml");
    config::init(&path).unwrap();
    assert!(config::init(&path).is_err());
    let defaults = config::load(Some(&path), Overrides::default()).unwrap();
    assert!(defaults.cpu_threads > 0);
    assert_eq!(defaults.data_dir, dir.path().join(".bde"));

    fs::write(
        &path,
        "cpu_threads = 2\ndata_dir = 'output'\n[worker]\ntimeout_ms = 1000",
    )
    .unwrap();
    let overrides = Overrides {
        cpu_threads: Some(3),
        ..Overrides::default()
    };
    let config = config::load(Some(&path), overrides).unwrap();
    assert_eq!(config.cpu_threads, 3);
    assert_eq!(config.worker.timeout_ms, 1000);
    assert_eq!(config.data_dir, dir.path().join("output"));

    for invalid in [
        "cpu_threads = 0",
        "unknown = true",
        "[worker]\ntimeout_ms = 0",
        "broken = [",
    ] {
        fs::write(&path, invalid).unwrap();
        assert!(config::load(Some(&path), Overrides::default()).is_err());
    }
}

#[test]
fn reference_worker_round_trip() {
    let mut worker = Worker::new(WorkerConfig::default());
    worker.health().unwrap();
    assert!(worker.capabilities().unwrap()["python_version"].is_string());
    assert!(matches!(worker.request("unimplemented", json!({})),
        Err(Error::Rejected { code }) if code == "unsupported_method"));
    worker.health().unwrap();
    worker.shutdown().unwrap();
    worker.health().unwrap();
    worker.shutdown().unwrap();
}

#[test]
fn discovery_reports_host_and_separates_compute_verification() {
    let result = hardware::discover(std::path::Path::new("."));
    assert_eq!(result.cpu_architecture, std::env::consts::ARCH);
    assert!(result.verified_compute_devices.is_empty());
}
