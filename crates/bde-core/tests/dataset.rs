mod support;

use arrow_array::{Array, StringArray, UInt64Array};
use bde_core::dataset::{Error, ImportSpec, LicenseStatus, Source, Store};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    ops::ControlFlow,
    path::Path,
    sync::mpsc,
    thread,
    time::Duration,
};

fn spec(source: Source) -> ImportSpec {
    ImportSpec {
        source,
        dataset: "fixture".into(),
        revision: Some("v1".into()),
        license: None,
        license_status: LicenseStatus::Unknown,
    }
}

fn local(path: &Path) -> ImportSpec {
    spec(Source::Local { path: path.into() })
}

fn proceed(_: &bde_core::dataset::Import) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

#[test]
fn resume_replaces_only_uncommitted_shard() {
    let dir = support::private_tempdir().unwrap();
    let path = dir.path().join("docs.jsonl");
    let root = dir.path().join("store");
    let mut source = File::create(&path).unwrap();
    for i in 0..5000 {
        writeln!(source, r#"{{"text":"original text","id":{i},"license":"fixture","number":0.123456789123456789}}"#).unwrap();
    }
    drop(source);
    let mut store = Store::open(&root).unwrap();
    let job = store.stage(local(&path)).unwrap();
    let paused = store.resume(&job.id, |_| ControlFlow::Break(())).unwrap();
    assert!(!paused.complete);
    assert_eq!(paused.rows, 4096);
    let first = store.shard(&job.id, 0).unwrap().unwrap();
    let committed = fs::read(&first.path).unwrap();
    let orphan = first.path.with_file_name("00000000000000000001.parquet");
    fs::write(&orphan, "uncommitted file after rename").unwrap();
    fs::write(
        first.path.with_file_name("pending.parquet"),
        "partial write",
    )
    .unwrap();
    assert!(store.shard(&job.id, 1).unwrap().is_none());
    drop(store);

    fs::write(&path, "source was changed externally").unwrap();
    let mut store = Store::open(&root).unwrap();
    let done = store.resume(&job.id, proceed).unwrap();
    assert!(done.complete);
    assert_eq!(done.rows, 5000);
    assert_eq!(done.byte_offset, done.source_bytes);
    assert_eq!(done.shards, 2);
    assert_eq!(fs::read(&first.path).unwrap(), committed);
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "source was changed externally"
    );
    assert!(!root.join(&job.id).join("source.jsonl").exists());
    assert_eq!(store.resume(&job.id, proceed).unwrap().rows, 5000);

    let catalog = Store::open_read_only(&root).unwrap();
    let mut cursor = 0;
    for sequence in 0..done.shards {
        let shard = catalog.shard(&job.id, sequence).unwrap().unwrap();
        assert_eq!(shard.first_row, cursor);
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(File::open(shard.path).unwrap()).unwrap();
        assert_eq!(builder.schema().metadata()["bde.document_schema"], "1");
        for batch in builder.build().unwrap() {
            let batch = batch.unwrap();
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let original = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let text = batch
                .column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let hashes = batch
                .column(3)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let metadata = batch
                .column(4)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let rows = batch
                .column(5)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                assert_eq!(original.value(i), cursor.to_string());
                cursor += 1;
                assert_eq!(text.value(i), "original text");
                assert_eq!(ids.value(i), format!("{}:{cursor}", job.id));
                assert_eq!(
                    hashes.value(i),
                    format!("{:x}", Sha256::digest(b"original text"))
                );
                assert!(metadata.value(i).contains("0.123456789123456789"));
                assert!(metadata.value(i).contains("\"license\":\"fixture\""));
                assert_eq!(rows.value(i), cursor);
                assert!(!ids.is_null(i));
            }
        }
    }
    assert_eq!(cursor, 5000);
}

#[test]
fn malformed_and_oversize_records_do_not_advance_checkpoint() {
    let dir = support::private_tempdir().unwrap();
    let mut store = Store::open(&dir.path().join("store")).unwrap();
    let path = dir.path().join("bad.jsonl");
    for bad in [b"bad json".to_vec(), vec![b'x'; 1024 * 1024 + 1]] {
        let mut file = File::create(&path).unwrap();
        writeln!(file, r#"{{"text":"valid but uncommitted"}}"#).unwrap();
        file.write_all(&bad).unwrap();
        drop(file);
        let job = store.stage(local(&path)).unwrap();
        assert!(matches!(
            store.resume(&job.id, proceed),
            Err(Error::Record { row: 2, .. })
        ));
        let failed = store.inspect(&job.id).unwrap();
        assert_eq!(failed.rows, 0);
        assert_eq!(failed.byte_offset, 0);
        assert!(failed.last_error.is_some());
        assert!(store.shard(&job.id, 0).unwrap().is_none());
    }
}

#[test]
fn same_length_snapshot_change_blocks_ingestion_and_resume() {
    let dir = support::private_tempdir().unwrap();
    let path = dir.path().join("docs.jsonl");
    let root = dir.path().join("store");
    let mut store = Store::open(&root).unwrap();
    for already_started in [false, true] {
        fs::write(
            &path,
            "{\"text\":\"original\"}\n".repeat(4097 + usize::from(already_started)),
        )
        .unwrap();
        let job = store.stage(local(&path)).unwrap();
        let checkpoint = if already_started {
            store.resume(&job.id, |_| ControlFlow::Break(())).unwrap()
        } else {
            job
        };
        let snapshot = root.join(&checkpoint.id).join("source.jsonl");
        let original = fs::read_to_string(&snapshot).unwrap();
        let changed = original.replace("original", "modified");
        assert_eq!(original.len(), changed.len());
        fs::write(snapshot, changed).unwrap();

        assert!(matches!(
            store.resume(&checkpoint.id, proceed),
            Err(Error::Snapshot)
        ));
        let state = store.inspect(&checkpoint.id).unwrap();
        assert_eq!(state.byte_offset, checkpoint.byte_offset);
        assert_eq!(state.shards, checkpoint.shards);
        assert!(store.shard(&state.id, state.shards).unwrap().is_none());
        assert!(
            !root
                .join(&state.id)
                .join(format!("{:020}.parquet", state.shards))
                .exists()
        );
    }
}

#[cfg(unix)]
#[test]
fn new_store_catalog_and_published_shard_are_private() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = support::private_tempdir().unwrap();
    let root = fixture.path().join("store");
    let source = fixture.path().join("fixture.jsonl");
    fs::write(&source, br#"{"text":"private fixture"}"#).unwrap();
    let mut store = Store::open(&root).unwrap();
    let staged = store.stage(local(&source)).unwrap();
    let snapshot = root.join(&staged.id).join("source.jsonl");
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o077;
    assert_eq!(mode(&root), 0);
    assert_eq!(mode(snapshot.parent().unwrap()), 0);
    assert_eq!(mode(&snapshot), 0);
    assert_eq!(mode(&root.join("catalog.sqlite3")), 0);
    store.resume(&staged.id, proceed).unwrap();
    assert_eq!(mode(&store.shard(&staged.id, 0).unwrap().unwrap().path), 0);
    drop(store);
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(
        Store::open(&root),
        Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::PermissionDenied
    ));
    assert_eq!(mode(&root), 0o055);
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(
        Store::open(&root)
            .unwrap()
            .inspect(&staged.id)
            .unwrap()
            .complete
    );
}

#[test]
fn explicit_remote_import_checks_digest_and_resumes_offline() {
    let dir = support::private_tempdir().unwrap();
    let payload = br#"{"text":"remote text","id":"original"}"#;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/dataset.jsonl", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for _ in 0..3 {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            loop {
                let mut line = String::new();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
            }
            let mut stream = reader.into_inner();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
                payload.len()
            )
            .unwrap();
            stream.write_all(payload).unwrap();
            stream.write_all(b"\r\n0\r\n\r\n").unwrap();
        }
    });
    let root = dir.path().join("store");
    let mut store = Store::open(&root).unwrap();
    let wrong = spec(Source::Remote {
        url: url.clone(),
        sha256: "0".repeat(64),
    });
    assert!(matches!(store.stage(wrong), Err(Error::Checksum)));
    let remote = spec(Source::Remote {
        url,
        sha256: format!("{:x}", Sha256::digest(payload)),
    });
    let limit = payload.len() as u64 - 1;
    assert!(matches!(
        store.stage_with_remote_limit(remote.clone(), limit),
        Err(Error::DownloadLimit { limit: actual }) if actual == limit
    ));
    assert!(!root.join(".remote-pending").exists());
    let catalog = rusqlite::Connection::open(root.join("catalog.sqlite3")).unwrap();
    let imports: u64 = catalog
        .query_row("SELECT count(*) FROM imports", [], |row| row.get(0))
        .unwrap();
    assert_eq!(imports, 0);
    let staged = store
        .stage_with_remote_limit(remote.clone(), limit + 1)
        .unwrap();
    server.join().unwrap();
    drop(store);
    let mut store = Store::open(&root).unwrap();
    assert_eq!(
        store.stage_with_remote_limit(remote, 0).unwrap().id,
        staged.id
    );
    assert!(matches!(
        store.stage_with_remote_limit(
            spec(Source::Remote {
                url: "http://127.0.0.1:1/uncached".into(),
                sha256: "0".repeat(64)
            }),
            0,
        ),
        Err(Error::Invalid(_))
    ));
    assert_eq!(store.resume(&staged.id, proceed).unwrap().rows, 1);
}

#[test]
fn active_ingestion_rejects_changed_bytes_before_publishing_next_shard() {
    let dir = support::private_tempdir().unwrap();
    let root = dir.path().join("store");
    let source = dir.path().join("data.jsonl");
    let line = format!(r#"{{"text":"{}"}}"#, "a".repeat(120));
    fs::write(&source, format!("{line}\n").repeat(6000)).unwrap();
    let mut store = Store::open(&root).unwrap();
    let job = store.stage(local(&source)).unwrap();
    let path = root.join(&job.id).join("source.jsonl");
    let mut checkpoint = None;
    let result = store.resume(&job.id, |state| {
        use std::io::{Seek, SeekFrom};

        assert!(checkpoint.is_none());
        let mut file = File::options().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(state.byte_offset + 10)).unwrap();
        file.write_all(b"b").unwrap();
        checkpoint = Some(state.byte_offset);
        ControlFlow::Continue(())
    });
    assert!(matches!(result, Err(Error::Snapshot)));
    let state = store.inspect(&job.id).unwrap();
    assert_eq!(Some(state.byte_offset), checkpoint);
    assert_eq!(state.shards, 1);
    assert!(store.shard(&job.id, 1).unwrap().is_none());
    assert!(
        !root
            .join(&job.id)
            .join("00000000000000000001.parquet")
            .exists()
    );
    fs::copy(&source, &path).unwrap();
    let complete = store.resume(&job.id, proceed).unwrap();
    assert!(complete.complete);
    assert_eq!(complete.rows, 6000);
    assert_eq!(complete.shards, 2);
}

#[test]
fn remote_staging_serializes_downloads_and_counts_retained_snapshots() {
    use bde_core::dataset::DEFAULT_MAX_REMOTE_BYTES;

    let dir = support::private_tempdir().unwrap();
    let root = dir.path().join("store");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let body = br#"{"text":"remote fixture"}"#;
    let remote = |name: &str| {
        spec(Source::Remote {
            url: format!("{base}/{name}"),
            sha256: format!("{:x}", Sha256::digest(body)),
        })
    };
    let mut store = Store::open(&root).unwrap();
    let (accepted, observed) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        accepted.send(()).unwrap();
        if released.recv_timeout(Duration::from_secs(5)).is_ok() {
            let mut reader = BufReader::new(&mut stream);
            loop {
                let mut line = String::new();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
            }
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(body).unwrap();
        }
    });
    let first_spec = remote("first");
    let other_root = root.clone();
    let first = thread::spawn(move || Store::open(&other_root).unwrap().stage(first_spec));
    observed.recv_timeout(Duration::from_secs(5)).unwrap();
    let competing = store.stage(remote("competing"));
    release.send(()).unwrap();
    let first = first.join().unwrap().unwrap();
    server.join().unwrap();
    assert!(matches!(competing, Err(Error::RemoteBusy)));
    assert!(!root.join(".remote-pending").exists());

    let retained = root.join(&first.id).join("source.jsonl");
    File::options()
        .write(true)
        .open(retained)
        .unwrap()
        .set_len(DEFAULT_MAX_REMOTE_BYTES)
        .unwrap();
    fs::write(root.join(".remote-pending"), b"crash before rename").unwrap();
    let orphan = root.join("f".repeat(64));
    fs::create_dir(&orphan).unwrap();
    fs::write(orphan.join("source.jsonl"), b"crash before commit").unwrap();
    assert!(matches!(
        store.stage(remote("budget")),
        Err(Error::RemoteBudget)
    ));
    assert!(!root.join(".remote-pending").exists());
    assert!(!orphan.join("source.jsonl").exists());
    assert_eq!(
        store
            .stage_with_remote_limit(remote("first"), 0)
            .unwrap()
            .id,
        first.id
    );
}

#[test]
fn rejects_newer_catalog_schema() {
    let dir = support::private_tempdir().unwrap();
    drop(Store::open(dir.path()).unwrap());
    let db = rusqlite::Connection::open(dir.path().join("catalog.sqlite3")).unwrap();
    db.pragma_update(None, "user_version", 42).unwrap();
    assert!(matches!(Store::open(dir.path()), Err(Error::Schema(42))));
    assert!(matches!(
        Store::open_read_only(dir.path()),
        Err(Error::Schema(42))
    ));
}

#[test]
fn checkpoint_survives_abrupt_process_exit() {
    const CHILD_ROOT: &str = "BDE_TEST_ABRUPT_EXIT_ROOT";
    const CHILD_ID: &str = "BDE_TEST_ABRUPT_EXIT_ID";
    if let Some(root) = std::env::var_os(CHILD_ROOT) {
        let id = std::env::var(CHILD_ID).unwrap();
        let mut store = Store::open(Path::new(&root)).unwrap();
        store.resume(&id, |_| std::process::exit(43)).unwrap();
        panic!("child failed to reach the first checkpoint");
    }
    let dir = support::private_tempdir().unwrap();
    let root = dir.path().join("store");
    let path = dir.path().join("docs.jsonl");
    fs::write(&path, "{\"text\":\"fixture\"}\n".repeat(5000)).unwrap();
    let mut store = Store::open(&root).unwrap();
    let id = store.stage(local(&path)).unwrap().id;
    drop(store);
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "checkpoint_survives_abrupt_process_exit"])
        .env(CHILD_ROOT, &root)
        .env(CHILD_ID, &id)
        .output()
        .unwrap()
        .status;
    assert_eq!(status.code(), Some(43));
    let mut store = Store::open(&root).unwrap();
    assert_eq!(store.inspect(&id).unwrap().rows, 4096);
    assert_eq!(store.resume(&id, proceed).unwrap().rows, 5000);
    assert_eq!(store.shard(&id, 1).unwrap().unwrap().row_count, 904);
}

#[test]
fn concurrent_resumes_share_the_same_checkpoint() {
    let dir = support::private_tempdir().unwrap();
    let root = dir.path().join("store");
    let path = dir.path().join("docs.jsonl");
    fs::write(&path, "{\"text\":\"fixture\"}\n".repeat(10000)).unwrap();
    let mut store = Store::open(&root).unwrap();
    let id = store.stage(local(&path)).unwrap().id;
    let gate = std::sync::Barrier::new(2);
    thread::scope(|scope| {
        let peer = scope.spawn(|| {
            let mut other = Store::open(&root).unwrap();
            gate.wait();
            other.resume(&id, proceed).unwrap()
        });
        gate.wait();
        assert_eq!(store.resume(&id, proceed).unwrap().rows, 10000);
        assert_eq!(peer.join().unwrap().rows, 10000);
    });
    assert_eq!(store.inspect(&id).unwrap().shards, 3);
}

#[test]
fn failed_catalog_write_does_not_expose_renamed_shard() {
    let dir = support::private_tempdir().unwrap();
    let root = dir.path().join("store");
    let path = dir.path().join("docs.jsonl");
    fs::write(&path, "{\"text\":\"fixture\"}\n").unwrap();
    let mut store = Store::open(&root).unwrap();
    let id = store.stage(local(&path)).unwrap().id;
    let raw = rusqlite::Connection::open(root.join("catalog.sqlite3")).unwrap();
    raw.execute_batch(
        "CREATE TRIGGER fail_shard BEFORE INSERT ON shards
         BEGIN SELECT RAISE(ABORT, 'injected catalog error'); END;",
    )
    .unwrap();
    assert!(matches!(store.resume(&id, proceed), Err(Error::Sql(_))));
    assert!(
        root.join(&id)
            .join("00000000000000000000.parquet")
            .is_file()
    );
    assert_eq!(store.inspect(&id).unwrap().byte_offset, 0);
    assert!(store.shard(&id, 0).unwrap().is_none());
    raw.execute_batch("DROP TRIGGER fail_shard").unwrap();
    assert_eq!(store.resume(&id, proceed).unwrap().rows, 1);
    assert_eq!(store.shard(&id, 0).unwrap().unwrap().row_count, 1);
}
