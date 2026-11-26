mod support;

use bde_core::{
    dataset::{ImportSpec, LicenseStatus, Source, Store},
    evaluation::{
        Chunk, Criterion, Error, EvaluationStore, Evaluator, EvaluatorIdentity, Label, Outcome,
        Policy, ResultRow, Selection,
    },
    processing::{Policy as ProcessingPolicy, Processor},
};
use serde_json::json;
use std::{fs, ops::ControlFlow, path::Path};

fn policy() -> Policy {
    Policy {
        criteria: ["clarity", "structure"]
            .into_iter()
            .map(|id| Criterion {
                id: id.into(),
                instruction: "Rate this fixture on a scale from 1 to 5".into(),
                labels: vec![
                    Label {
                        text: " 1".into(),
                        value: 1.0,
                    },
                    Label {
                        text: " 5".into(),
                        value: 5.0,
                    },
                ],
            })
            .collect(),
    }
}

fn fixture(root: &Path) -> (Processor, String) {
    let file = root.join("data.jsonl");
    fs::write(
        &file,
        (1..=8)
            .map(|index| format!("{{\"text\":\"Training-free test sample {index}\"}}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let mut source = Store::open(root).unwrap();
    let import = source
        .stage(ImportSpec {
            source: Source::Local { path: file },
            dataset: "isolated-fixture".into(),
            revision: Some("v1".into()),
            license: None,
            license_status: LicenseStatus::Unknown,
        })
        .unwrap();
    source
        .resume(&import.id, |_| ControlFlow::Continue(()))
        .unwrap();
    let mut processor = Processor::open(root).unwrap();
    let job = processor
        .run(
            &source,
            &import.id,
            &ProcessingPolicy {
                near_distance: 0,
                ..ProcessingPolicy::default()
            },
            None,
            1,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    (processor, job.id)
}

struct Mock {
    identity: EvaluatorIdentity,
    calls: usize,
    fail: bool,
}

impl Mock {
    fn new() -> Self {
        Self {
            identity: EvaluatorIdentity {
                implementation: "fixture".into(),
                model: "mock".into(),
                revision: "v1".into(),
                configuration: json!({"fixture":true}),
            },
            calls: 0,
            fail: false,
        }
    }
}

impl Evaluator for Mock {
    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }

    fn evaluate(&mut self, policy: &Policy, chunks: &[Chunk<'_>]) -> Result<Vec<ResultRow>, Error> {
        self.calls += chunks.len();
        if self.fail {
            return Ok(Vec::new());
        }
        chunks
            .iter()
            .map(|chunk| {
                let index = chunk
                    .text
                    .split_whitespace()
                    .next_back()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                let mut scores: Vec<_> = policy
                    .criteria
                    .iter()
                    .map(|criterion| {
                        json!({
                            "criterion": criterion.id, "value": if index % 2 == 0 { 5 } else { 1 },
                        })
                    })
                    .collect();
                if index == 4 {
                    scores[1]["criterion"] = json!("clarity");
                }
                if index == 7 {
                    scores.pop();
                }
                if index == 5 {
                    scores[0]["value"] = json!(6);
                }
                let outcome = if index == 6 {
                    json!({"error":"token_limit"})
                } else {
                    json!({"scores":scores})
                };
                let bytes =
                    serde_json::to_vec(&json!({"chunk_id":chunk.id,"outcome":outcome})).unwrap();
                ResultRow::parse_json(&bytes)
            })
            .collect()
    }
}

#[test]
fn validates_resumes_and_filters_without_evaluator() {
    let dir = support::private_tempdir().unwrap();
    let (processor, id) = fixture(dir.path());
    let mut store = EvaluationStore::open(dir.path()).unwrap();
    let mut mock = Mock::new();
    let policy = policy();
    let mut competing = EvaluationStore::open(dir.path()).unwrap();
    let paused = store
        .run(&processor, &id, &policy, 2, &mut mock, |job| {
            if job.scored == 0 {
                let mut second = Mock::new();
                assert!(matches!(
                    competing.run(&processor, &id, &policy, 2, &mut second, |_| {
                        ControlFlow::Continue(())
                    }),
                    Err(Error::Busy)
                ));
                assert_eq!(second.calls, 0);
            }
            if job.scored == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(paused.next_row, 2);
    assert_eq!(mock.calls, 2);
    assert!(
        store
            .visit(&paused.id, Some(&Selection::default()), |_| Ok(
                ControlFlow::Continue(())
            ))
            .is_err()
    );

    mock.fail = true;
    assert!(matches!(
        store.run(&processor, &id, &policy, 2, &mut mock, |_| {
            ControlFlow::Continue(())
        }),
        Err(Error::Misaligned)
    ));
    let failed = store.inspect(&paused.id).unwrap();
    assert_eq!(failed.last_failure.as_deref(), Some("misaligned_reply"));
    assert_eq!(failed.next_row, 2);
    let raw = rusqlite::Connection::open(dir.path().join("evaluation/catalog.sqlite3")).unwrap();
    raw.execute_batch(
        "CREATE TRIGGER fail_checkpoint BEFORE UPDATE OF next_row ON jobs
         BEGIN SELECT RAISE(ABORT, 'injected checkpoint failure'); END;",
    )
    .unwrap();
    mock.fail = false;
    assert!(matches!(
        store.run(&processor, &id, &policy, 2, &mut mock, |_| {
            ControlFlow::Continue(())
        }),
        Err(Error::Sql(_))
    ));
    let persisted: u64 = raw
        .query_row("SELECT count(*) FROM records", [], |row| row.get(0))
        .unwrap();
    assert_eq!(persisted, 2);
    assert_eq!(store.inspect(&paused.id).unwrap().next_row, 2);
    raw.execute_batch("DROP TRIGGER fail_checkpoint").unwrap();
    drop(store);

    let mut resumed = Mock::new();
    let mut store = EvaluationStore::open(dir.path()).unwrap();
    let done = store
        .run(&processor, &id, &policy, 2, &mut resumed, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.id, paused.id);
    assert_eq!((done.scored, done.errors, resumed.calls), (4, 4, 6));
    assert!(done.complete && done.last_failure.is_none());
    store
        .run(&processor, &id, &policy, 2, &mut resumed, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(resumed.calls, 6);

    let inspect = EvaluationStore::open_read_only(dir.path()).unwrap();
    let mut ordinals = Vec::new();
    inspect
        .visit(&done.id, None, |record| {
            if [3, 4, 6].contains(&record.ordinal) {
                assert!(
                    matches!(record.outcome, Outcome::Error(ref code) if code == "invalid_result")
                );
            }
            if record.ordinal == 5 {
                assert!(
                    matches!(record.outcome, Outcome::Error(ref code) if code == "token_limit")
                );
            }
            ordinals.push(record.ordinal);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(ordinals, (0..8).collect::<Vec<_>>());
    for (minimum, expected) in [(1.0, 4), (5.0, 2), (5.1, 0)] {
        let mut count = 0;
        let selection = Selection {
            minimums: [("clarity".into(), minimum), ("structure".into(), minimum)].into(),
        };
        inspect
            .visit(&done.id, Some(&selection), |_| {
                count += 1;
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        assert_eq!(count, expected);
    }
    let unknown = Selection {
        minimums: [("unknown".into(), 0.0)].into(),
    };
    assert!(
        inspect
            .visit(&done.id, Some(&unknown), |_| Ok(ControlFlow::Continue(())))
            .is_err()
    );
}

#[test]
fn native_prompt_identity_isolated_and_checkpoint_resumes_unchanged_records() {
    let dir = support::private_tempdir().unwrap();
    let (processor, processing_id) = fixture(dir.path());
    let policy = policy();
    let mut store = EvaluationStore::open(dir.path()).unwrap();

    // Legacy raw configuration completes with the existing score-record shape.
    let mut raw = Mock::new();
    let raw_done = store
        .run(&processor, &processing_id, &policy, 2, &mut raw, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert!(raw_done.complete);
    let raw_id = raw_done.id.clone();
    let mut raw_scores = 0;
    let mut raw_errors = 0;
    store
        .visit(&raw_id, None, |record| {
            match record.outcome {
                Outcome::Scores(scores) => {
                    raw_scores += 1;
                    for score in scores {
                        let value = serde_json::to_value(score).unwrap();
                        assert_eq!(value.as_object().unwrap().len(), 2);
                        assert!(value.get("criterion").is_some());
                        assert!(value.get("value").is_some());
                    }
                }
                Outcome::Error(_) => raw_errors += 1,
            }
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(raw_scores + raw_errors, 8);

    let mut native = Mock::new();
    native.identity.configuration = json!({
        "options": {"prompt_format":"native_chat","enable_thinking":false},
        "prompt_schema":"native-chat-json-chunk-v1",
        "chat_template_sha256":"fixture-template-a"
    });
    let paused = store
        .run(&processor, &processing_id, &policy, 2, &mut native, |job| {
            if job.scored == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(paused.next_row, 2);
    assert_ne!(paused.id, raw_id);
    let persisted = store.inspect(&paused.id).unwrap();
    assert_eq!(
        persisted.spec.evaluator.configuration["options"]["prompt_format"],
        "native_chat"
    );
    assert_eq!(
        persisted.spec.evaluator.configuration["options"]["enable_thinking"],
        false
    );
    assert_eq!(
        persisted.spec.evaluator.configuration["chat_template_sha256"],
        "fixture-template-a"
    );

    // A different template identity creates a separate job and cannot reuse this checkpoint.
    let mut changed_template = Mock::new();
    changed_template.identity.configuration = json!({
        "options": {"prompt_format":"native_chat","enable_thinking":false},
        "prompt_schema":"native-chat-json-chunk-v1",
        "chat_template_sha256":"fixture-template-b"
    });
    let other = store
        .run(
            &processor,
            &processing_id,
            &policy,
            2,
            &mut changed_template,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    assert!(other.complete);
    assert_ne!(other.id, paused.id);
    assert_eq!(store.inspect(&paused.id).unwrap().next_row, 2);
    assert!(store.inspect(&raw_id).unwrap().complete);

    drop(store);
    let mut resumed = Mock::new();
    resumed.identity = native.identity;
    let mut store = EvaluationStore::open(dir.path()).unwrap();
    let done = store
        .run(&processor, &processing_id, &policy, 2, &mut resumed, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.id, paused.id);
    assert!(done.complete);
    assert_eq!(resumed.calls, 6);
    let mut count = 0;
    store
        .visit(&done.id, None, |_| {
            count += 1;
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(count, 8);
}

#[test]
fn parser_rejects_unstructured_and_oversized_replies() {
    for bad in [
        &b"free-form text"[..],
        br#"{"chunk_id":"c","outcome":{"scores":[{"criterion":"a","value":"9"}]}}"#,
        br#"{"chunk_id":"c","outcome":{"scores":[{"criterion":"a","value":9,"explanation":"unrequested"}]}}"#,
        br#"{"chunk_id":"c","outcome":{"scores":[{"criterion":"a","value":1e999}]}}"#,
    ] {
        assert!(ResultRow::parse_json(bad).is_err());
    }
    assert!(ResultRow::parse_json(&vec![b' '; 20_000]).is_err());
    let mut invalid = policy();
    invalid.criteria[0].labels[1].value = f64::NAN;
    assert!(invalid.validate().is_err());
}

#[test]
fn abrupt_exit_releases_job_and_keeps_only_committed_rows() {
    const ROOT: &str = "BDE_EVAL_CHILD_ROOT";
    const ID: &str = "BDE_EVAL_CHILD_ID";
    const OUT: &str = "BDE_EVAL_CHILD_JOB";
    if let Some(root) = std::env::var_os(ROOT) {
        let root = Path::new(&root);
        let processor = Processor::open_read_only(root).unwrap();
        let mut store = EvaluationStore::open(root).unwrap();
        store
            .run(
                &processor,
                &std::env::var(ID).unwrap(),
                &policy(),
                2,
                &mut Mock::new(),
                |job| {
                    if job.next_row == 2 {
                        fs::write(std::env::var_os(OUT).unwrap(), &job.id).unwrap();
                        std::process::exit(79);
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        panic!("child did not reach the first checkpoint");
    }
    let dir = support::private_tempdir().unwrap();
    let (processor, id) = fixture(dir.path());
    let job_file = dir.path().join("job");
    let exit = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "abrupt_exit_releases_job_and_keeps_only_committed_rows",
        ])
        .env(ROOT, dir.path())
        .env(ID, &id)
        .env(OUT, &job_file)
        .output()
        .unwrap();
    assert_eq!(exit.status.code(), Some(79));
    let job = fs::read_to_string(job_file).unwrap();
    let mut store = EvaluationStore::open(dir.path()).unwrap();
    assert_eq!(store.inspect(&job).unwrap().next_row, 2);
    let mut mock = Mock::new();
    let done = store
        .run(&processor, &id, &policy(), 2, &mut mock, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.id, job);
    assert_eq!((done.scored + done.errors, mock.calls), (8, 6));
}
