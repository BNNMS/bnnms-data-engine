mod support;

use bde_core::{
    dataset::{ImportSpec, LicenseStatus, Source as ImportSource, Store},
    generation::{
        Error, FieldType, GenerationStore, Generator, GeneratorIdentity, Origin, Outcome,
        Parameters, Policy, Reply, ReplyOutcome, Request, Source, Task, TokenUsage,
    },
    processing::{Policy as ProcessPolicy, Processor},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, ops::ControlFlow, path::Path};

fn plan() -> Policy {
    Policy {
        run: "isolated_test".into(),
        source: Source::Independent {
            tasks: vec![
                Task {
                    id: "first".into(),
                    instruction: "Return a fictional place marker.".into(),
                    count: 3,
                },
                Task {
                    id: "second".into(),
                    instruction: "Return a fictional weather marker.".into(),
                    count: 2,
                },
            ],
        },
        fields: [
            ("text".into(), FieldType::String),
            ("rank".into(), FieldType::Integer),
        ]
        .into(),
        parameters: Parameters {
            batch_size: 2,
            ..Parameters::default()
        },
    }
}

struct Mock {
    identity: GeneratorIdentity,
    calls: Vec<String>,
    wrong: bool,
}

impl Mock {
    fn new() -> Self {
        Self {
            identity: GeneratorIdentity {
                implementation: "deterministic_fixture".into(),
                model: "mock".into(),
                revision: "1".into(),
                configuration: json!({"fixture":true}),
            },
            calls: vec![],
            wrong: false,
        }
    }
}

impl Generator for Mock {
    fn identity(&self) -> &GeneratorIdentity {
        &self.identity
    }

    fn generate(
        &mut self,
        parameters: &Parameters,
        requests: &[Request],
    ) -> Result<Vec<Reply>, Error> {
        assert!(requests.len() <= parameters.batch_size);
        self.calls.extend(requests.iter().map(|req| req.id.clone()));
        Ok(requests
            .iter()
            .map(|request| Reply {
                request_id: if self.wrong {
                    "wrong-id".into()
                } else {
                    request.id.clone()
                },
                outcome: if request.id.ends_with(":1") {
                    ReplyOutcome::Output {
                        json: "{\"text\":1,\"rank\":2}".into(),
                        usage: None,
                    }
                } else {
                    ReplyOutcome::Output {
                        json: json!({"text":"fictional placeholder","rank":2}).to_string(),
                        usage: Some(TokenUsage {
                            input_tokens: 4,
                            generated_tokens: 8,
                        }),
                    }
                },
            })
            .collect())
    }
}

#[test]
fn validates_and_recovers_from_orphan_without_replaying_committed_generation() {
    let root = support::private_tempdir().unwrap();
    let mut store = GenerationStore::open(root.path()).unwrap();
    let plan = plan();
    let mut first = Mock::new();
    let mut competing = GenerationStore::open(root.path()).unwrap();
    let paused = store
        .run(&plan, &mut first, |job| {
            if job.shards == 0 {
                let mut other = Mock::new();
                assert!(matches!(
                    competing.run(&plan, &mut other, |_| ControlFlow::Continue(())),
                    Err(Error::Busy)
                ));
                assert!(other.calls.is_empty());
            }
            if job.shards == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!((paused.produced, paused.errors), (1, 1));
    let complete_first = store.shard(&paused.id, 0).unwrap().unwrap().path;
    let bytes = fs::read(&complete_first).unwrap();

    let mut mock = Mock::new();
    mock.wrong = true;
    assert!(matches!(
        store.run(&plan, &mut mock, |_| ControlFlow::Continue(())),
        Err(Error::Misaligned)
    ));
    assert_eq!(
        store.inspect(&paused.id).unwrap().last_failure.as_deref(),
        Some("misaligned_reply")
    );

    let raw = rusqlite::Connection::open(root.path().join("generation/catalog.sqlite3")).unwrap();
    raw.execute_batch(
        "CREATE TRIGGER fail_manifest BEFORE INSERT ON shards
        BEGIN SELECT RAISE(ABORT, 'injected manifest failure'); END;",
    )
    .unwrap();
    mock.wrong = false;
    assert!(matches!(
        store.run(&plan, &mut mock, |_| ControlFlow::Continue(())),
        Err(Error::Sql(_))
    ));
    let orphan = complete_first.with_file_name("00000000000000000001.parquet");
    assert!(orphan.exists());
    assert!(store.shard(&paused.id, 1).unwrap().is_none());
    raw.execute_batch("DROP TRIGGER fail_manifest").unwrap();
    drop(store);

    let mut store = GenerationStore::open(root.path()).unwrap();
    let mut resumed = Mock::new();
    let done = store
        .run(&plan, &mut resumed, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(done.id, paused.id);
    assert_eq!((done.produced, done.errors, done.shards), (4, 1, 3));
    assert!(done.complete && done.last_failure.is_none());
    assert_eq!(resumed.calls.len(), 3);
    assert!(resumed.calls[0].ends_with(":2"));
    assert_eq!(fs::read(complete_first).unwrap(), bytes);

    let reader = GenerationStore::open_read_only(root.path()).unwrap();
    let mut seen = Vec::new();
    reader
        .visit(&done.id, |record| {
            assert!(record.synthetic);
            assert_eq!(record.ordinal, seen.len() as u64);
            if record.ordinal == 1 {
                assert!(
                    matches!(record.outcome,Outcome::Error(ref code) if code=="schema_mismatch")
                );
                assert!(record.content_sha256.is_none());
            }
            if let Outcome::Output(payload) = &record.outcome {
                assert_eq!(
                    record.content_sha256,
                    Some(format!(
                        "{:x}",
                        Sha256::digest(serde_json::to_vec(payload)?)
                    ))
                );
                assert_eq!(record.usage.unwrap().generated_tokens, 8);
            }
            let Origin::Independent { task_id, item } = record.origin else {
                panic!("expected task provenance");
            };
            assert_eq!(
                task_id,
                if record.ordinal < 3 {
                    "first"
                } else {
                    "second"
                }
            );
            assert_eq!(
                item,
                if record.ordinal < 3 {
                    record.ordinal
                } else {
                    record.ordinal - 3
                }
            );
            seen.push(record.id);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(seen.len(), 5);
    store
        .run(&plan, &mut resumed, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(resumed.calls.len(), 3);
}

#[test]
fn grounded_uses_chunk_references_and_does_not_change_originals() {
    let root = support::private_tempdir().unwrap();
    let path = root.path().join("fixture.jsonl");
    let source = b"{\"text\":\"The isolated source describes moss.\"}\n{\"text\":\"A different source describes clouds.\"}\n";
    fs::write(&path, source).unwrap();
    let mut input = Store::open(root.path()).unwrap();
    let import = input
        .stage(ImportSpec {
            source: ImportSource::Local { path: path.clone() },
            dataset: "isolated".into(),
            revision: None,
            license: None,
            license_status: LicenseStatus::Unknown,
        })
        .unwrap();
    input
        .resume(&import.id, |_| ControlFlow::Continue(()))
        .unwrap();
    let mut processor = Processor::open(root.path()).unwrap();
    let chunks = processor
        .run(
            &input,
            &import.id,
            &ProcessPolicy {
                near_distance: 0,
                ..ProcessPolicy::default()
            },
            None,
            1,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let mut plan = plan();
    plan.source = Source::Grounded {
        processing_id: chunks.id.clone(),
        instruction: "Return an isolated summary marker.".into(),
    };
    plan.parameters.batch_size = 1;
    let mut store = GenerationStore::open(root.path()).unwrap();
    let partial = store
        .run(&plan, &mut Mock::new(), |job| {
            if job.shards == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(partial.source_row, 1);
    let mut mock = Mock::new();
    let done = store
        .run(&plan, &mut mock, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(done.id, partial.id);
    assert_eq!(mock.calls.len(), 1);
    let mut observed = 0;
    store
        .visit(&done.id, |record| {
            let Origin::Grounded {
                processing_id,
                chunk_id,
                source_sha256,
            } = record.origin
            else {
                panic!("missing source provenance");
            };
            assert_eq!(processing_id, chunks.id);
            assert!(chunk_id.starts_with(&chunks.id));
            let text = [
                "The isolated source describes moss.",
                "A different source describes clouds.",
            ][observed];
            assert_eq!(
                source_sha256,
                format!("{:x}", Sha256::digest(text.as_bytes()))
            );
            assert_eq!(
                record.prompt_sha256,
                format!(
                    "{:x}",
                    Sha256::digest(
                        plan.prompt("Return an isolated summary marker.", Some(text))?
                            .as_bytes()
                    )
                )
            );
            observed += 1;
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(observed, 2);
    assert_eq!(fs::read(path).unwrap(), source);
    assert_eq!(input.inspect(&import.id).unwrap().rows, 2);
}

#[test]
fn abrupt_exit_releases_lock_and_resume_starts_at_next_item() {
    const ROOT: &str = "BDE_GENERATION_TEST_ROOT";
    if let Some(root) = std::env::var_os(ROOT) {
        let mut store = GenerationStore::open(Path::new(&root)).unwrap();
        store
            .run(&plan(), &mut Mock::new(), |job| {
                if job.shards == 1 {
                    std::process::exit(73);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        panic!("checkpoint child did not exit");
    }
    let root = support::private_tempdir().unwrap();
    let exit = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "abrupt_exit_releases_lock_and_resume_starts_at_next_item",
        ])
        .env(ROOT, root.path())
        .output()
        .unwrap();
    assert_eq!(exit.status.code(), Some(73));
    let mut store = GenerationStore::open(root.path()).unwrap();
    let mut generator = Mock::new();
    let done = store
        .run(&plan(), &mut generator, |_| ControlFlow::Continue(()))
        .unwrap();
    assert!(done.complete);
    assert_eq!(generator.calls.len(), 3);
    assert!(generator.calls[0].ends_with(":2"));
}

#[test]
fn output_schema_is_strict_and_bounded() {
    let plan = plan();
    for invalid in [
        "unstructured",
        "[]",
        "{\"text\":\"valid\",\"rank\":2} trailing",
        "{\"text\":\"a\",\"text\":\"b\",\"rank\":2}",
        "{\"text\":\"a\",\"rank\":2,\"extra\":true}",
        "{\"text\":\"a\"}",
        "{\"rank\":1.5,\"text\":\"a\"}",
    ] {
        assert!(plan.parse_output(invalid).is_err(), "{invalid}");
    }
    assert!(plan.parse_output("{\"text\":\"ok\",\"rank\":2}").is_ok());
    assert_eq!(
        plan.parse_output(&"x".repeat(128 * 1024 + 1)).unwrap_err(),
        "output_size_limit"
    );
}

#[test]
fn structured_output_rejects_extraneous_text_duplicate_keys_and_wrong_types() {
    let policy = plan();
    assert!(
        policy
            .parse_output(r#"{"text":"fixture","rank":1}"#)
            .is_ok()
    );
    for raw in [
        r#"{"text":"fixture"} extra"#,
        r#"{"text":"first","text":"second"}"#,
        r#"{"text":[{"key":1,"key":2}]}"#,
        r#"{"text":"#,
    ] {
        assert_eq!(policy.parse_output(raw), Err("invalid_json"));
    }
    assert_eq!(
        policy.parse_output(r#"{"text":42}"#),
        Err("schema_mismatch")
    );
}

#[test]
fn formatting_provenance_distinguishes_completed_jobs() {
    let root = support::private_tempdir().unwrap();
    let mut store = GenerationStore::open(root.path()).unwrap();
    let policy = plan();
    let mut generator = Mock::new();
    let raw = store
        .run(&policy, &mut generator, |_| ControlFlow::Continue(()))
        .unwrap();
    generator.identity.configuration["options"] =
        json!({"prompt_format":"native_chat","enable_thinking":false});
    generator.identity.configuration["chat_template_sha256"] = json!("fixture digest");
    let chat = store
        .run(&policy, &mut generator, |_| ControlFlow::Continue(()))
        .unwrap();
    generator.identity.configuration["options"]["enable_thinking"] = json!(true);
    let thinking = store
        .run(&policy, &mut generator, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_ne!(raw.id, chat.id);
    assert_ne!(thinking.id, chat.id);
    assert!(store.inspect(&raw.id).unwrap().complete);
}

#[test]
fn native_chat_identity_resumes_after_checkpoint() {
    let root = support::private_tempdir().unwrap();
    let policy = plan();
    let mut generator = Mock::new();
    generator.identity.configuration = json!({
        "options": {"prompt_format":"native_chat","enable_thinking":false},
        "chat_template_sha256":"fixture digest",
    });
    let mut store = GenerationStore::open(root.path()).unwrap();
    let paused = store
        .run(&policy, &mut generator, |job| {
            if job.shards == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(!paused.complete);
    let first = store.shard(&paused.id, 0).unwrap().unwrap().path;
    let original = fs::read(&first).unwrap();
    drop(store);

    let mut resumed = Mock::new();
    resumed.identity = generator.identity;
    let mut store = GenerationStore::open(root.path()).unwrap();
    let done = store
        .run(&policy, &mut resumed, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(done.id, paused.id);
    assert!(done.complete);
    assert_eq!(resumed.calls.len(), 3);
    assert!(resumed.calls[0].ends_with(":2"));
    assert_eq!(fs::read(first).unwrap(), original);
}
