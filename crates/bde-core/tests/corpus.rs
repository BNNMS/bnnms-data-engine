mod support;

use bde_core::{
    corpus::{
        Candidate, Catalog, Check, Content, CorpusPlan, CorpusSource, Decision, Error, Method,
        Source, Status, Validation, Validator, ValidatorSpec,
    },
    dataset::{ImportSpec, LicenseStatus, Source as LocalSource, Store},
    evaluation::{self, EvaluationStore, Evaluator, EvaluatorIdentity, Selection},
    generation::{self, GenerationStore, Generator, GeneratorIdentity},
    processing::{Policy as ProcessPolicy, Processor},
};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    ops::ControlFlow,
    path::Path,
};

fn fixture(root: &Path, count: u64) -> String {
    let file_path = root.join("source.jsonl");
    let mut file = BufWriter::new(fs::File::create(&file_path).unwrap());
    for i in 0..count {
        writeln!(
            file,
            "{{\"text\":\"Isolated teaching-free placeholder {i}.\"}}"
        )
        .unwrap();
    }
    file.flush().unwrap();
    let mut source = Store::open(root).unwrap();
    let job = source
        .stage(ImportSpec {
            source: LocalSource::Local { path: file_path },
            dataset: "isolated".into(),
            revision: Some("test_1".into()),
            license: Some("fixture license".into()),
            license_status: LicenseStatus::Declared,
        })
        .unwrap();
    source
        .resume(&job.id, |_| ControlFlow::Continue(()))
        .unwrap();
    Processor::open(root)
        .unwrap()
        .run(
            &source,
            &job.id,
            &ProcessPolicy {
                near_distance: 0,
                ..ProcessPolicy::default()
            },
            None,
            2,
            |_| ControlFlow::Continue(()),
        )
        .unwrap()
        .id
}

fn rule(source: Source) -> CorpusSource {
    CorpusSource {
        source,
        verification: None,
        evaluation: None,
        selection: Selection::default(),
        allowed_statuses: vec![Status::Verified, Status::Unverified],
    }
}

fn plan(id: &str) -> CorpusPlan {
    CorpusPlan {
        name: "fixture".into(),
        parent: None,
        require_declared_license: false,
        sources: vec![rule(Source::Chunks { id: id.into() })],
    }
}

struct Review(Method);
impl Validator for Review {
    fn spec(&self) -> ValidatorSpec {
        ValidatorSpec {
            id: "fixture_review".into(),
            revision: "test_1".into(),
            method: self.0,
            configuration: json!({}),
        }
    }
    fn check(&mut self, record: &Candidate) -> Result<Check, Error> {
        let Content::Text(text) = &record.content else {
            panic!("expected text")
        };
        let decision = if text.contains("1.") {
            Decision::Uncertain
        } else if text.contains("2.") {
            Decision::Fail
        } else {
            Decision::Pass
        };
        Ok(Check {
            decision,
            code: "fixture_check".into(),
            evidence: Some("fixture://isolated-evidence/v1".into()),
        })
    }
}

struct Scores(EvaluatorIdentity);
impl Evaluator for Scores {
    fn identity(&self) -> &EvaluatorIdentity {
        &self.0
    }
    fn evaluate(
        &mut self,
        _: &evaluation::Policy,
        chunks: &[evaluation::Chunk<'_>],
    ) -> Result<Vec<evaluation::ResultRow>, evaluation::Error> {
        Ok(chunks
            .iter()
            .map(|chunk| evaluation::ResultRow {
                chunk_id: chunk.id.into(),
                outcome: evaluation::Outcome::Scores(vec![evaluation::Score {
                    criterion: "clarity".into(),
                    value: if chunk.text.contains("3.") { 1.0 } else { 3.0 },
                }]),
            })
            .collect())
    }
}

#[test]
fn facts_scores_versions_and_audit() {
    let dir = support::private_tempdir().unwrap();
    let id = fixture(dir.path(), 4);
    let mut catalog = Catalog::open(dir.path()).unwrap();
    let validation = Validation {
        source: Source::Chunks { id: id.clone() },
        exact_duplicates: true,
    };
    let structural = catalog
        .verify(&validation, &mut [], |_| ControlFlow::Continue(()))
        .unwrap();
    catalog
        .visit_findings(&structural.id, |row| {
            assert_eq!(row.status, Status::Unverified);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    let model = catalog
        .verify(&validation, &mut [&mut Review(Method::ModelReview)], |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    catalog
        .visit_findings(&model.id, |row| {
            assert_eq!(row.status, Status::Uncertain);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    let fact = catalog
        .verify(
            &validation,
            &mut [&mut Review(Method::IndependentEvidence)],
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let mut statuses = Vec::new();
    catalog
        .visit_findings(&fact.id, |row| {
            statuses.push(row.status);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(
        statuses,
        [
            Status::Verified,
            Status::Uncertain,
            Status::Rejected,
            Status::Verified
        ]
    );

    let mut scores = Scores(EvaluatorIdentity {
        implementation: "fixture".into(),
        model: "mock".into(),
        revision: "1".into(),
        configuration: json!({}),
    });
    let scoring = evaluation::Policy {
        criteria: vec![evaluation::Criterion {
            id: "clarity".into(),
            instruction: "Fixture".into(),
            labels: vec![
                evaluation::Label {
                    text: "1".into(),
                    value: 1.0,
                },
                evaluation::Label {
                    text: "3".into(),
                    value: 3.0,
                },
            ],
        }],
    };
    let evaluation = EvaluationStore::open(dir.path())
        .unwrap()
        .run(
            &Processor::open_read_only(dir.path()).unwrap(),
            &id,
            &scoring,
            4,
            &mut scores,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let mut plan = plan(&id);
    plan.sources[0].evaluation = Some(evaluation.id);
    plan.sources[0].verification = Some(fact.id);
    plan.sources[0]
        .selection
        .minimums
        .insert("clarity".into(), 2.0);
    let first = catalog
        .compose(&plan, |_| ControlFlow::Continue(()))
        .unwrap()
        .version
        .unwrap();
    assert_eq!(catalog.manifest(&first).unwrap().statistics.selected, 1);
    assert_eq!(
        catalog
            .compose(&plan, |_| ControlFlow::Continue(()))
            .unwrap()
            .version
            .unwrap(),
        first
    );
    plan.parent = Some(first.clone());
    plan.sources[0]
        .selection
        .minimums
        .insert("clarity".into(), 1.0);
    plan.sources[0].allowed_statuses.push(Status::Uncertain);
    let second = catalog
        .compose(&plan, |_| ControlFlow::Continue(()))
        .unwrap()
        .version
        .unwrap();
    assert_ne!(first, second);
    let later = catalog.audit(&second).unwrap();
    assert_eq!(later.statistics.selected, 3);
    assert_eq!(later.statistics.by_status[&Status::Uncertain], 1);
    assert_eq!(later.plan.parent, Some(first.clone()));
    let mut listed = 0;
    catalog
        .visit_versions("fixture", |_| {
            listed += 1;
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(listed, 2);
    let mut ids = vec![];
    catalog
        .visit_references(&second, |row| {
            ids.push(row.record_id);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(ids.len(), 3);
    let path = catalog.referenced_path(&first, 0, 0).unwrap();
    assert_eq!(path, catalog.referenced_path(&second, 0, 0).unwrap());

    let raw = rusqlite::Connection::open(dir.path().join("corpus/catalog.sqlite3")).unwrap();
    assert!(raw.execute("UPDATE refs SET digest='mutated'", []).is_err());
    assert!(
        raw.execute("UPDATE builds SET version=NULL WHERE version=?1", [&first])
            .is_err()
    );
    let original = fs::read(&path).unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"tampered")
        .unwrap();
    assert!(matches!(
        catalog.audit(&first),
        Err(Error::Integrity("referenced shard digest mismatch"))
    ));
    fs::write(&path, original).unwrap();
    assert_eq!(catalog.audit(&first).unwrap().statistics.selected, 1);
}

struct Synthetic(GeneratorIdentity);
impl Generator for Synthetic {
    fn identity(&self) -> &GeneratorIdentity {
        &self.0
    }
    fn generate(
        &mut self,
        _: &generation::Parameters,
        requests: &[generation::Request],
    ) -> Result<Vec<generation::Reply>, generation::Error> {
        Ok(requests
            .iter()
            .map(|request| generation::Reply {
                request_id: request.id.clone(),
                outcome: generation::ReplyOutcome::Output {
                    json: "{\"text\":\"repeat fixture\"}".into(),
                    usage: None,
                },
            })
            .collect())
    }
}

#[test]
fn grounded_verification_and_duplicate_findings_stay_separate() {
    let dir = support::private_tempdir().unwrap();
    let id = fixture(dir.path(), 3);
    let mut generator = Synthetic(GeneratorIdentity {
        implementation: "fixture".into(),
        model: "mock".into(),
        revision: "1".into(),
        configuration: json!({}),
    });
    let generated = GenerationStore::open(dir.path())
        .unwrap()
        .run(
            &generation::Policy {
                run: "grounded_fixture".into(),
                source: generation::Source::Grounded {
                    processing_id: id.clone(),
                    instruction: "Isolated test".into(),
                },
                fields: [("text".into(), generation::FieldType::String)].into(),
                parameters: generation::Parameters::default(),
            },
            &mut generator,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let source = Source::Synthetic { id: generated.id };
    let mut catalog = Catalog::open(dir.path()).unwrap();
    let verification = catalog
        .verify(
            &Validation {
                source: source.clone(),
                exact_duplicates: true,
            },
            &mut [],
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let mut rows = Vec::new();
    catalog
        .visit_findings(&verification.id, |row| {
            rows.push(row);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(rows[0].status, Status::Unverified);
    assert_eq!(rows[1].findings[0].check.code, "exact_duplicate");
    assert_eq!(rows[2].status, Status::Rejected);
    let mut plan = plan(&id);
    let mut extra = rule(source);
    extra.verification = Some(verification.id);
    plan.sources.push(extra);
    let output = catalog
        .compose(&plan, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(
        (
            output.statistics.original,
            output.statistics.synthetic,
            output.statistics.excluded
        ),
        (3, 1, 2)
    );
    let read_only = Catalog::open_read_only(dir.path()).unwrap();
    read_only.audit(&output.version.unwrap()).unwrap();
}

#[test]
fn composition_resumes_after_abrupt_exit_and_rollback() {
    const ROOT: &str = "BDE_COMPOSE_CHILD_ROOT";
    const ID: &str = "BDE_COMPOSE_CHILD_ID";
    const OUT: &str = "BDE_COMPOSE_CHILD_OUTPUT";
    if let Some(root) = std::env::var_os(ROOT) {
        let mut catalog = Catalog::open(Path::new(&root)).unwrap();
        catalog
            .compose(&plan(&std::env::var(ID).unwrap()), |job| {
                if job.next_shard == 1 {
                    fs::write(std::env::var_os(OUT).unwrap(), &job.id).unwrap();
                    std::process::exit(79);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        panic!("child did not stop after commit");
    }
    let dir = support::private_tempdir().unwrap();
    let id = fixture(dir.path(), 4097);
    let checkpoint = dir.path().join("job");
    let exit = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "composition_resumes_after_abrupt_exit_and_rollback",
        ])
        .env(ROOT, dir.path())
        .env(ID, &id)
        .env(OUT, &checkpoint)
        .output()
        .unwrap();
    assert_eq!(exit.status.code(), Some(79));
    let build = fs::read_to_string(checkpoint).unwrap();
    let mut catalog = Catalog::open(dir.path()).unwrap();
    assert_eq!(
        catalog.composition(&build).unwrap().statistics.selected,
        4096
    );
    let raw = rusqlite::Connection::open(dir.path().join("corpus/catalog.sqlite3")).unwrap();
    raw.execute_batch(
        "CREATE TRIGGER test_fail BEFORE UPDATE OF next_shard ON builds
        BEGIN SELECT RAISE(ABORT, 'fixture rollback'); END;",
    )
    .unwrap();
    assert!(matches!(
        catalog.compose(&plan(&id), |_| ControlFlow::Continue(())),
        Err(Error::Sql(_))
    ));
    assert_eq!(
        catalog.composition(&build).unwrap().statistics.selected,
        4096
    );
    assert_eq!(
        raw.query_row("SELECT count(*) FROM refs", [], |row| row.get::<_, u64>(0))
            .unwrap(),
        4096
    );
    raw.execute_batch("DROP TRIGGER test_fail").unwrap();
    let resumed = catalog
        .compose(&plan(&id), |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(resumed.id, build);
    assert_eq!(resumed.statistics.selected, 4097);
    let version = resumed.version.unwrap();
    drop(raw);
    drop(catalog);
    fs::rename(
        dir.path().join("corpus"),
        dir.path().join("previous_corpus"),
    )
    .unwrap();
    let rebuilt = Catalog::open(dir.path())
        .unwrap()
        .compose(&plan(&id), |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(rebuilt.version, Some(version));
}

#[test]
fn verification_rolls_back_findings_and_duplicate_index_on_validator_error() {
    struct Flaky {
        calls: usize,
        fail: bool,
    }
    impl Validator for Flaky {
        fn spec(&self) -> ValidatorSpec {
            ValidatorSpec {
                id: "missing_evidence_fixture".into(),
                revision: "1".into(),
                method: Method::IndependentEvidence,
                configuration: json!({}),
            }
        }
        fn check(&mut self, _: &Candidate) -> Result<Check, Error> {
            self.calls += 1;
            if self.fail && self.calls == 2 {
                return Err(Error::Invalid("fixture failure"));
            }
            Ok(Check {
                decision: Decision::Pass,
                code: "missing_evidence".into(),
                evidence: None,
            })
        }
    }
    let dir = support::private_tempdir().unwrap();
    let id = fixture(dir.path(), 4);
    let mut catalog = Catalog::open(dir.path()).unwrap();
    let plan = Validation {
        source: Source::Chunks { id },
        exact_duplicates: true,
    };
    let mut checkpoint = None;
    assert!(matches!(
        catalog.verify(
            &plan,
            &mut [&mut Flaky {
                calls: 0,
                fail: true
            }],
            |job| {
                checkpoint = Some(job.id.clone());
                ControlFlow::Continue(())
            }
        ),
        Err(Error::Invalid("fixture failure"))
    ));
    let checkpoint = checkpoint.unwrap();
    assert_eq!(catalog.verification(&checkpoint).unwrap().rows, 0);
    catalog
        .visit_findings(&checkpoint, |_| {
            panic!("uncommitted rows must be invisible")
        })
        .unwrap();
    let result = catalog
        .verify(
            &plan,
            &mut [&mut Flaky {
                calls: 0,
                fail: false,
            }],
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    assert_eq!(result.id, checkpoint);
    assert_eq!(result.rows, 4);
    catalog
        .visit_findings(&checkpoint, |row| {
            assert_eq!(row.status, Status::Uncertain);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
}
