use serde_json::{Value, from_slice};
use std::process::Command;

#[test]
fn init_config_and_doctor() {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bde"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap()
    };
    assert!(run(&["init", "--json"]).status.success());
    assert!(!run(&["init"]).status.success());

    let output = run(&["config", "--cpu-threads", "2", "--json"]);
    assert!(output.status.success());
    let config: Value = from_slice(&output.stdout).unwrap();
    assert_eq!(config["cpu_threads"], 2);

    let output = run(&["doctor", "--json"]);
    assert!(output.status.success());
    let report: Value = from_slice(&output.stdout).unwrap();
    let event: Value = from_slice(&output.stderr).unwrap();
    assert!(report["worker_capabilities"]["python_version"].is_string());
    assert_eq!(event["event"], "worker_check_passed");

    let output = run(&["doctor", "--python", "./missing-python", "--json"]);
    assert!(!output.status.success());
    let report: Value = from_slice(&output.stdout).unwrap();
    assert!(report["worker_error"].is_string());
    assert!(report["hardware"]["cpu_architecture"].is_string());
}

#[test]
fn dataset_commands_expose_provenance_and_progress() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("source.jsonl"), "{\"text\":\"fixture\"}\n").unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bde"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap()
    };
    let output = run(&[
        "ingest",
        "--local",
        "source.jsonl",
        "--dataset",
        "fixture",
        "--incompatible-license",
        "--json",
    ]);
    assert!(output.status.success(), "{:?}", output);
    let result: Value = from_slice(&output.stdout).unwrap();
    let id = result["id"].as_str().unwrap();
    assert_eq!(result["rows"], 1);
    assert_eq!(result["spec"]["license_status"], "incompatible");
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("license_incompatible")
    );

    let invalid = run(&[
        "ingest",
        "--local",
        "source.jsonl",
        "--dataset",
        "fixture",
        "--max-remote-bytes",
        "10",
    ]);
    assert!(!invalid.status.success());
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("--max-remote-bytes requires --remote")
    );

    let inspected = run(&["inspect", "--id", id, "--json"]);
    assert!(inspected.status.success());
    assert_eq!(from_slice::<Value>(&inspected.stdout).unwrap(), result);
    let resumed = run(&["resume", "--id", id, "--json"]);
    assert!(resumed.status.success());
    assert_eq!(from_slice::<Value>(&resumed.stdout).unwrap(), result);
}

#[test]
fn clean_and_inspect_processing_job() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("source.jsonl"),
        "{\"text\":\"A fixture with several simple words.\"}\n{\"text\":\"A fixture with several simple words.\"}\n",
    ).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bde"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap()
    };
    let ingest = run(&[
        "ingest",
        "--local",
        "source.jsonl",
        "--dataset",
        "fixture",
        "--json",
    ]);
    assert!(ingest.status.success());
    let source: Value = from_slice(&ingest.stdout).unwrap();
    let cleaned = run(&["clean", "--id", source["id"].as_str().unwrap(), "--json"]);
    assert!(cleaned.status.success(), "{cleaned:?}");
    let job: Value = from_slice(&cleaned.stdout).unwrap();
    assert_eq!(job["chunks"], 1);
    assert_eq!(job["exact_duplicates"], 1);
    let inspected = run(&[
        "inspect",
        "--processing-id",
        job["id"].as_str().unwrap(),
        "--json",
    ]);
    assert!(inspected.status.success());
    assert_eq!(from_slice::<Value>(&inspected.stdout).unwrap(), job);
}

#[test]
fn verification_and_corpus_cli_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("source.jsonl"),
        "{\"text\":\"An isolated verification fixture.\"}\n",
    )
    .unwrap();
    let run = |args: &[&str]| {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_bde"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let imported = run(&[
        "ingest",
        "--local",
        "source.jsonl",
        "--dataset",
        "fixture",
        "--json",
    ]);
    let processed = run(&["clean", "--id", imported["id"].as_str().unwrap(), "--json"]);
    let id = processed["id"].as_str().unwrap();
    std::fs::write(
        dir.path().join("verify.toml"),
        format!("[source]\nkind = \"chunks\"\nid = \"{id}\"\n"),
    )
    .unwrap();
    let verification = run(&["verify", "--policy", "verify.toml", "--json"]);
    let verification_id = verification["id"].as_str().unwrap();
    let finding = run(&["inspect", "--verification-id", verification_id, "--records"]);
    assert_eq!(finding["status"], "unverified");
    std::fs::write(dir.path().join("compose.toml"),format!(
        "name = \"fixture\"\n[[sources]]\nverification = \"{verification_id}\"\n[sources.source]\nkind = \"chunks\"\nid = \"{id}\"\n"
    )).unwrap();
    let built = run(&["compose", "--policy", "compose.toml", "--json"]);
    let version = built["version"].as_str().unwrap();
    assert_eq!(
        run(&["inspect", "--corpus-id", version, "--records"])["record_id"],
        finding["record_id"]
    );
    assert!(run(&["inspect", "--corpus-id", version, "--shards"])["sha256"].is_string());
    let manifest = run(&["audit", "--corpus-id", version, "--json"]);
    assert_eq!(manifest["statistics"]["selected"], 1);
    assert_eq!(run(&["versions", "--name", "fixture"]), manifest);
}
