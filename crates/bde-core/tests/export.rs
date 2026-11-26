mod support;

use arrow_array::{Array, BooleanArray, StringArray, UInt64Array};
use bde_core::{
    corpus::{Catalog, CorpusPlan, CorpusSource, Source, Status},
    dataset::{ImportSpec, LicenseStatus, Source as Input, Store},
    evaluation::Selection,
    export::{self, Format},
    generation::{self, GenerationStore, Generator},
    processing::{Policy, Processor},
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    ops::ControlFlow,
    path::Path,
};

struct FixtureGenerator(generation::GeneratorIdentity);

impl Generator for FixtureGenerator {
    fn identity(&self) -> &generation::GeneratorIdentity {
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
                    json:
                        "{\"text\":\"Isolated synthetic fixture\",\"metadata\":{\"fixture\":true}}"
                            .into(),
                    usage: None,
                },
            })
            .collect())
    }
}

fn fixture(root: &Path) -> (Catalog, String, CorpusPlan) {
    let source = root.join("source.jsonl");
    fs::write(
        &source,
        "{\"id\":\"doc\",\"text\":\"Café fixture.\\n\\nOne more line.\"}\n",
    )
    .unwrap();
    let mut input = Store::open(root).unwrap();
    let imported = input
        .stage(ImportSpec {
            source: Input::Local { path: source },
            dataset: "isolated_export".into(),
            revision: Some("1".into()),
            license: Some("fixture license".into()),
            license_status: LicenseStatus::Declared,
        })
        .unwrap();
    input
        .resume(&imported.id, |_| ControlFlow::Continue(()))
        .unwrap();
    let processed = Processor::open(root)
        .unwrap()
        .run(&input, &imported.id, &Policy::default(), None, 1, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    let mut fake = FixtureGenerator(generation::GeneratorIdentity {
        implementation: "synthetic_fixture".into(),
        model: "mock".into(),
        revision: "1".into(),
        configuration: json!({}),
    });
    let generated = GenerationStore::open(root)
        .unwrap()
        .run(
            &generation::Policy {
                run: "isolated".into(),
                source: generation::Source::Grounded {
                    processing_id: processed.id.clone(),
                    instruction: "Produce a test fixture.".into(),
                },
                fields: [
                    ("text".into(), generation::FieldType::String),
                    ("metadata".into(), generation::FieldType::Object),
                ]
                .into(),
                parameters: generation::Parameters::default(),
            },
            &mut fake,
            |_| ControlFlow::Continue(()),
        )
        .unwrap();
    let sources = [
        Source::Chunks { id: processed.id },
        Source::Synthetic { id: generated.id },
    ]
    .into_iter()
    .map(|source| CorpusSource {
        source,
        verification: None,
        evaluation: None,
        selection: Selection::default(),
        allowed_statuses: vec![Status::Unverified],
    })
    .collect();
    let plan = CorpusPlan {
        name: "isolated_export".into(),
        parent: None,
        require_declared_license: true,
        sources,
    };
    let mut catalog = Catalog::open(root).unwrap();
    let version = catalog
        .compose(&plan, |_| ControlFlow::Continue(()))
        .unwrap()
        .version
        .unwrap();
    (catalog, version, plan)
}

#[test]
fn exports_match_and_bundle_verification_detects_tampering() {
    let temp = support::private_tempdir().unwrap();
    let (catalog, version, _) = fixture(temp.path());
    let jsonl = temp.path().join("jsonl");
    let parquet = temp.path().join("parquet");
    assert_eq!(
        export::write_bundle(&catalog, &version, Format::Jsonl, &jsonl)
            .unwrap()
            .rows,
        2
    );
    assert_eq!(
        export::write_bundle(&catalog, &version, Format::Parquet, &parquet)
            .unwrap()
            .rows,
        2
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for path in [&jsonl, &parquet] {
            assert_eq!(path.metadata().unwrap().permissions().mode() & 0o077, 0);
        }
        for path in [
            jsonl.join("data/records.jsonl"),
            parquet.join("data/part-000000000000.parquet"),
        ] {
            assert_eq!(path.metadata().unwrap().permissions().mode() & 0o077, 0);
        }
    }
    let expected: Vec<Value> = fs::read_to_string(jsonl.join("data/records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(expected[0]["text"], "Café fixture.\n\nOne more line.");
    assert!(expected[0]["document_id"].is_string());
    assert_eq!(expected[1]["origin"]["mode"], "grounded");
    assert_eq!(expected[1]["payload"]["metadata"]["fixture"], true);
    assert!(expected[1]["text"].is_null());

    let builder = ParquetRecordBatchReaderBuilder::try_new(
        File::open(parquet.join("data/part-000000000000.parquet")).unwrap(),
    )
    .unwrap();
    let properties = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .unwrap();
    assert!(
        properties
            .iter()
            .any(|value| value.key == "bde.corpus_version"
                && value.value.as_deref() == Some(&version))
    );
    let mut index = 0;
    for batch in builder.build().unwrap() {
        let batch = batch.unwrap();
        let strings = |name| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
        };
        let counts = |name| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
        };
        let flags = batch
            .column_by_name("synthetic")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let expected = &expected[index];
            for key in [
                "corpus_version",
                "source_id",
                "record_id",
                "content_sha256",
                "status",
                "text",
                "document_id",
            ] {
                let col = strings(key);
                assert_eq!(
                    (!col.is_null(row)).then(|| col.value(row)),
                    expected[key].as_str()
                );
            }
            for key in ["ordinal", "source", "shard", "row", "token_count"] {
                let col = counts(key);
                assert_eq!(
                    (!col.is_null(row)).then(|| col.value(row)),
                    expected[key].as_u64()
                );
            }
            for (field, column) in [("payload", "payload_json"), ("origin", "origin_json")] {
                let col = strings(column);
                let value = if col.is_null(row) {
                    Value::Null
                } else {
                    serde_json::from_str(col.value(row)).unwrap()
                };
                assert_eq!(value, expected[field]);
            }
            assert_eq!(flags.value(row), expected["synthetic"].as_bool().unwrap());
            index += 1;
        }
    }
    assert_eq!(index, 2);
    let before = export::check_bundle(&jsonl).unwrap();
    let again = export::write_bundle(&catalog, &version, Format::Jsonl, &jsonl).unwrap();
    assert_eq!(before.inventory_sha256, again.inventory_sha256);
    assert!(export::write_bundle(&catalog, &version, Format::Parquet, &jsonl).is_err());
    fs::OpenOptions::new()
        .append(true)
        .open(jsonl.join("data/records.jsonl"))
        .unwrap()
        .write_all(b"corrupt")
        .unwrap();
    assert!(export::check_bundle(&jsonl).is_err());
    assert!(export::write_bundle(&catalog, &version, Format::Jsonl, &jsonl).is_err());
}

#[test]
fn export_restarts_after_abrupt_exit_and_preserves_unrelated_output() {
    const ROOT: &str = "BDE_EXPORT_CHILD_ROOT";
    const VERSION: &str = "BDE_EXPORT_CHILD_VERSION";
    if let Some(root) = std::env::var_os(ROOT) {
        let root = Path::new(&root);
        let catalog = Catalog::open_read_only(root).unwrap();
        export::write_bundle_with_progress(
            &catalog,
            &std::env::var(VERSION).unwrap(),
            Format::Jsonl,
            &root.join("out"),
            |rows| {
                if rows == 1 {
                    std::process::exit(71);
                }
            },
        )
        .unwrap();
        panic!("child failed to interrupt");
    }
    let temp = support::private_tempdir().unwrap();
    let (catalog, version, _) = fixture(temp.path());
    let exit = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "export_restarts_after_abrupt_exit_and_preserves_unrelated_output",
        ])
        .env(ROOT, temp.path())
        .env(VERSION, &version)
        .output()
        .unwrap();
    assert_eq!(exit.status.code(), Some(71));
    let out = temp.path().join("out");
    assert!(!out.join("manifest.json").exists());
    assert!(export::check_bundle(&out).is_err());
    let bundle = export::write_bundle(&catalog, &version, Format::Jsonl, &out).unwrap();
    assert_eq!(bundle.rows, 2);
    assert_eq!(
        fs::read_to_string(out.join("data/records.jsonl"))
            .unwrap()
            .lines()
            .count(),
        2
    );
    let foreign = temp.path().join("foreign");
    fs::create_dir(&foreign).unwrap();
    fs::write(foreign.join("keep"), "fixture").unwrap();
    assert!(export::write_bundle(&catalog, &version, Format::Jsonl, &foreign).is_err());
    assert_eq!(fs::read_dir(&foreign).unwrap().count(), 1);
    assert_eq!(fs::read_to_string(foreign.join("keep")).unwrap(), "fixture");
}

#[test]
fn source_damage_cannot_publish_a_bundle_and_empty_exports_are_valid() {
    let temp = support::private_tempdir().unwrap();
    let (mut catalog, version, mut plan) = fixture(temp.path());
    for source in &mut plan.sources {
        source.allowed_statuses = vec![Status::Verified];
    }
    let empty = catalog
        .compose(&plan, |_| ControlFlow::Continue(()))
        .unwrap()
        .version
        .unwrap();
    let output = temp.path().join("empty");
    assert_eq!(
        export::write_bundle(&catalog, &empty, Format::Parquet, &output)
            .unwrap()
            .rows,
        0
    );
    let part = File::open(output.join("data/part-000000000000.parquet")).unwrap();
    assert_eq!(
        ParquetRecordBatchReaderBuilder::try_new(part)
            .unwrap()
            .metadata()
            .file_metadata()
            .num_rows(),
        0
    );
    let path = catalog.referenced_path(&version, 0, 0).unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(b"corrupt")
        .unwrap();
    let damaged = temp.path().join("bad");
    assert!(export::write_bundle(&catalog, &version, Format::Jsonl, &damaged).is_err());
    assert!(!damaged.join("manifest.json").exists());
}
