mod support;

use arrow_array::{StringArray, UInt64Array};
use bde_core::{
    dataset::{ImportSpec, LicenseStatus, Source, Store},
    processing::{Policy, Processor},
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    ops::ControlFlow,
    path::Path,
};

fn ingest(root: &Path, path: &Path) -> (Store, String) {
    let mut store = Store::open(root).unwrap();
    let staged = store
        .stage(ImportSpec {
            source: Source::Local { path: path.into() },
            dataset: "processing-fixture".into(),
            revision: None,
            license: None,
            license_status: LicenseStatus::Unknown,
        })
        .unwrap();
    let done = store
        .resume(&staged.id, |_| ControlFlow::Continue(()))
        .unwrap();
    (store, done.id)
}

fn rows(path: &Path) -> Vec<(String, String, String, u64)> {
    let mut rows = Vec::new();
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    assert_eq!(reader.schema().metadata()["bde.chunk_schema"], "1");
    for batch in reader.build().unwrap() {
        let batch = batch.unwrap();
        let strings = |name| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
        };
        let lengths = batch
            .column_by_name("token_count")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        for index in 0..batch.num_rows() {
            rows.push((
                strings("chunk_id").value(index).into(),
                strings("document_id").value(index).into(),
                strings("text").value(index).into(),
                lengths.value(index),
            ));
        }
    }
    rows
}

#[test]
fn normalization_filters_and_both_duplicate_modes() {
    let temp = support::private_tempdir().unwrap();
    let path = temp.path().join("documents");
    let first = "Cafe\u{301} river archive notes explain layered sediments";
    let input = [
        format!("  {first}\r\n "),
        "Café river archive notes explain layered sediments".into(),
        "CAFÉ RIVER ARCHIVE NOTES EXPLAIN LAYERED SEDIMENTS!".into(),
        "12345 -- 67890".into(),
        " Orchards support pollinators during midsummer and provide shade. ".into(),
    ];
    let mut output = File::create(&path).unwrap();
    for text in input {
        writeln!(output, "{}", json!({"text": text})).unwrap();
    }
    let original = fs::read(&path).unwrap();
    let (store, id) = ingest(temp.path(), &path);
    let mut processor = Processor::open(temp.path()).unwrap();
    let policy = Policy {
        min_letter_percent: 50,
        ..Policy::default()
    };
    let job = processor
        .run(&store, &id, &policy, None, 2, |_| ControlFlow::Continue(()))
        .unwrap();
    assert!(job.complete);
    assert_eq!(
        (
            job.chunks,
            job.filtered,
            job.exact_duplicates,
            job.near_duplicates
        ),
        (2, 1, 1, 1)
    );
    let output = rows(&processor.shard(&job.id, 0).unwrap().unwrap());
    assert_eq!(
        output[0].2,
        "Café river archive notes explain layered sediments"
    );
    assert_eq!(output[0].1, format!("{id}:1"));
    assert_eq!(output[1].1, format!("{id}:5"));
    assert_eq!(original, fs::read(&path).unwrap());
    let no_exact = Policy {
        exact_dedup: false,
        ..policy
    };
    let job = processor
        .run(&store, &id, &no_exact, None, 2, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(
        (job.chunks, job.exact_duplicates, job.near_duplicates),
        (3, 0, 1)
    );
}

#[test]
fn local_tokenizer_chunk_limits_and_paragraphs() {
    use tokenizers::{
        Tokenizer, models::wordpiece::WordPiece, pre_tokenizers::whitespace::WhitespaceSplit,
    };
    let temp = support::private_tempdir().unwrap();
    let tokenizer_path = temp.path().join("tokenizer.json");
    let vocab = temp.path().join("vocab.txt");
    fs::write(&vocab, "[UNK]\nword\ntoken\n##izer\n").unwrap();
    let mut tokenizer = Tokenizer::new(
        WordPiece::builder()
            .files(vocab.to_str().unwrap().to_owned())
            .unk_token("[UNK]".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer.save(&tokenizer_path, false).unwrap();

    let path = temp.path().join("documents");
    let paragraph = "word ".repeat(13).trim_end().to_owned();
    let text = format!("{paragraph}\n\n{} tokenizer", "word ".repeat(39));
    fs::write(&path, json!({"text": text}).to_string()).unwrap();
    let (store, id) = ingest(temp.path(), &path);
    let mut processor = Processor::open(temp.path()).unwrap();
    let policy = Policy {
        target_tokens: 16,
        max_tokens: 20,
        exact_dedup: false,
        near_distance: 0,
        ..Policy::default()
    };
    let job = processor
        .run(&store, &id, &policy, Some(&tokenizer_path), 3, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    let output = rows(&processor.shard(&job.id, 0).unwrap().unwrap());
    assert!(job.tokenizer.starts_with("sha256:"));
    assert_eq!(output[0].2, paragraph);
    assert!(output.iter().all(|row| row.3 <= 20));
    assert_eq!(output.iter().map(|row| row.3).sum::<u64>(), 54);
    assert_eq!(
        output
            .iter()
            .flat_map(|row| row.2.split_whitespace())
            .collect::<Vec<_>>(),
        text.split_whitespace().collect::<Vec<_>>()
    );
}

#[test]
fn resumes_after_rollback_with_stable_parallel_results() {
    let temp = support::private_tempdir().unwrap();
    let artifact = temp.path().join("m108.json");
    fs::write(
        &artifact,
        br#"{"kind":"bpe","alphabet":"","merges":[[118,114],[259,120]]}"#,
    )
    .unwrap();
    let tokenizer = Some(artifact.as_path());
    let path = temp.path().join("documents");
    let mut file = BufWriter::new(File::create(&path).unwrap());
    for index in 0..4100 {
        let value = if index == 4096 { 0 } else { index };
        writeln!(
            file,
            "{}",
            json!({"text": format!("source document number {value}")})
        )
        .unwrap();
    }
    file.flush().unwrap();
    let root = temp.path().join("a");
    let (source, id) = ingest(&root, &path);
    let policy = Policy {
        near_distance: 0,
        ..Policy::default()
    };
    let mut processor = Processor::open(&root).unwrap();
    let paused = processor
        .run(&source, &id, &policy, tokenizer, 1, |job| {
            if job.next_shard == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(paused.chunks, 4096);
    assert!(paused.tokenizer.starts_with("m108-byte-bpe-v1:sha256:"));
    let shard = processor.shard(&paused.id, 0).unwrap().unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(shard).unwrap()).unwrap();
    assert_eq!(
        reader.schema().metadata()["bde.tokenizer_format"],
        "m108-byte-bpe-v1"
    );
    assert_eq!(
        reader.schema().metadata()["bde.tokenizer"],
        paused.tokenizer
    );
    let first = fs::read(processor.shard(&paused.id, 0).unwrap().unwrap()).unwrap();
    let raw = rusqlite::Connection::open(root.join("processing/catalog.sqlite3")).unwrap();
    raw.execute_batch(
        "CREATE TRIGGER fail BEFORE UPDATE ON jobs
                       BEGIN SELECT RAISE(ABORT, 'injected checkpoint failure'); END;",
    )
    .unwrap();
    assert!(
        processor
            .run(&source, &id, &policy, tokenizer, 4, |_| {
                ControlFlow::Continue(())
            })
            .is_err()
    );
    assert!(processor.shard(&paused.id, 1).unwrap().is_none());
    assert!(
        root.join("processing")
            .join(&paused.id)
            .join("00000000000000000001.parquet")
            .is_file()
    );
    raw.execute_batch("DROP TRIGGER fail").unwrap();
    drop(processor);

    let mut processor = Processor::open(&root).unwrap();
    let done = processor
        .run(&source, &id, &policy, tokenizer, 4, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.id, paused.id);
    assert_eq!(
        (done.documents, done.chunks, done.exact_duplicates),
        (4100, 4099, 1)
    );
    assert_eq!(
        first,
        fs::read(processor.shard(&done.id, 0).unwrap().unwrap()).unwrap()
    );

    let second_root = temp.path().join("b");
    let (second, second_id) = ingest(&second_root, &path);
    let mut serial = Processor::open(&second_root).unwrap();
    let serial_job = serial
        .run(&second, &second_id, &policy, tokenizer, 1, |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.id, serial_job.id);
    for sequence in 0..done.next_shard {
        assert_eq!(
            rows(&processor.shard(&done.id, sequence).unwrap().unwrap()),
            rows(&serial.shard(&done.id, sequence).unwrap().unwrap())
        );
    }
}

#[test]
fn processing_checkpoint_survives_abrupt_exit() {
    const ROOT: &str = "BDE_PROCESS_TEST_CHILD_ROOT";
    const ID: &str = "BDE_PROCESS_TEST_CHILD_ID";
    let policy = Policy {
        near_distance: 0,
        ..Policy::default()
    };
    if let Some(root) = std::env::var_os(ROOT) {
        let root = Path::new(&root);
        let source = Store::open_read_only(root).unwrap();
        let mut processor = Processor::open(root).unwrap();
        processor
            .run(
                &source,
                &std::env::var(ID).unwrap(),
                &policy,
                None,
                2,
                |job| {
                    if job.next_shard == 1 {
                        std::process::exit(41);
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        panic!("child failed to reach first checkpoint");
    }

    let temp = support::private_tempdir().unwrap();
    let path = temp.path().join("documents");
    fs::write(&path, "{\"text\":\"repeated sample\"}\n".repeat(4100)).unwrap();
    let (source, id) = ingest(temp.path(), &path);
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "processing_checkpoint_survives_abrupt_exit"])
        .env(ROOT, temp.path())
        .env(ID, &id)
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(41));
    let mut processor = Processor::open(temp.path()).unwrap();
    let mut offsets = Vec::new();
    let complete = processor
        .run(&source, &id, &policy, None, 1, |job| {
            offsets.push(job.next_shard);
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(offsets, [1, 2]);
    assert_eq!(
        (
            complete.documents,
            complete.chunks,
            complete.exact_duplicates
        ),
        (4100, 1, 4099)
    );
    assert!(rows(&processor.shard(&complete.id, 1).unwrap().unwrap()).is_empty());
}
