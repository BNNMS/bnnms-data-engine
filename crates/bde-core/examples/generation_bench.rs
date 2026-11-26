//! End-to-end generation persistence benchmark with isolated synthetic fixtures.
#[path = "../tests/support/mod.rs"]
mod support;

use bde_core::{
    dataset::{ImportSpec, LicenseStatus, Source as ImportSource, Store},
    generation::{
        Error, FieldType, GenerationStore, Generator, GeneratorIdentity, Outcome, Parameters,
        Policy, Reply, ReplyOutcome, Request, Source, Task,
    },
    processing::{Policy as ProcessPolicy, Processor},
};
use serde_json::json;
use std::{
    error::Error as StdError,
    fs::{self, File},
    io::{BufWriter, Write},
    ops::ControlFlow,
    path::Path,
    time::{Duration, Instant},
};

struct Mock {
    identity: GeneratorIdentity,
    calls: u64,
    mock_time: Duration,
    payload: String,
}

impl Generator for Mock {
    fn identity(&self) -> &GeneratorIdentity {
        &self.identity
    }
    fn generate(&mut self, _: &Parameters, requests: &[Request]) -> Result<Vec<Reply>, Error> {
        let start = Instant::now();
        let replies = requests
            .iter()
            .map(|request| Reply {
                request_id: request.id.clone(),
                outcome: ReplyOutcome::Output {
                    json: self.payload.clone(),
                    usage: None,
                },
            })
            .collect();
        self.calls += requests.len() as u64;
        self.mock_time += start.elapsed();
        Ok(replies)
    }
}

fn grounded(root: &Path, count: u64) -> Result<Source, Box<dyn StdError>> {
    let path = root.join("only-for-testing.jsonl");
    let mut file = BufWriter::new(File::create(&path)?);
    for row in 0..count {
        writeln!(
            file,
            "{{\"text\":\"Isolated fixture {row} with a fictional landscape.\"}}"
        )?;
    }
    file.flush()?;
    let mut input = Store::open(root)?;
    let import = input.stage(ImportSpec {
        source: ImportSource::Local { path },
        dataset: "isolated-benchmark".into(),
        revision: Some("1".into()),
        license: None,
        license_status: LicenseStatus::Unknown,
    })?;
    input.resume(&import.id, |_| ControlFlow::Continue(()))?;
    let mut processor = Processor::open(root)?;
    let chunks = processor.run(
        &input,
        &import.id,
        &ProcessPolicy {
            near_distance: 0,
            ..ProcessPolicy::default()
        },
        None,
        4,
        |_| ControlFlow::Continue(()),
    )?;
    assert_eq!(chunks.chunks, count);
    Ok(Source::Grounded {
        processing_id: chunks.id,
        instruction: "Create an isolated test record.".into(),
    })
}

fn peak_rss_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let sample = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    Some(sample.split_whitespace().nth(1)?.parse::<f64>().ok()? / 1024.0)
}

fn main() -> Result<(), Box<dyn StdError>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "independent".into());
    let count = args
        .next()
        .map_or(Ok(16384), |value| value.parse::<u64>())?;
    let batch_size = args.next().map_or(Ok(32), |value| value.parse::<usize>())?;
    if !(128..=1_000_000).contains(&count) {
        return Err("use 128 to 1,000,000 records".into());
    }
    let directory = support::private_tempdir_builder().tempdir_in(".")?;
    let source = match mode.as_str() {
        "grounded" => grounded(directory.path(), count)?,
        "independent" => Source::Independent {
            tasks: vec![Task {
                id: "fixture".into(),
                instruction: "Create an independent test record.".into(),
                count,
            }],
        },
        _ => return Err("mode must be grounded or independent".into()),
    };
    let policy = Policy {
        run: "benchmark".into(),
        source,
        fields: [("summary".into(), FieldType::String)].into(),
        parameters: Parameters {
            batch_size,
            ..Parameters::default()
        },
    };
    let mut mock = Mock {
        identity: GeneratorIdentity {
            implementation: "benchmark_fixture".into(),
            model: "mock".into(),
            revision: "1".into(),
            configuration: json!({"isolated":true}),
        },
        calls: 0,
        mock_time: Duration::ZERO,
        payload: json!({"summary":"Fictional notes for an isolated test. ".repeat(16)}).to_string(),
    };
    let mut store = GenerationStore::open(directory.path())?;
    let start = Instant::now();
    let paused = store.run(&policy, &mut mock, |job| {
        if job.produced >= count / 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })?;
    let first_seconds = start.elapsed().as_secs_f64();
    drop(store);
    let before = mock.calls;
    let restart = Instant::now();
    let mut store = GenerationStore::open(directory.path())?;
    let mut first_resumed = None;
    let done = store.run(&policy, &mut mock, |job| {
        if job.produced > paused.produced && first_resumed.is_none() {
            first_resumed = Some(restart.elapsed().as_secs_f64());
        }
        ControlFlow::Continue(())
    })?;
    let resume_seconds = restart.elapsed().as_secs_f64();
    assert_eq!((done.produced, done.errors, mock.calls), (count, 0, count));
    let start = Instant::now();
    let mut visited = 0;
    store.visit(&done.id, |record| {
        assert!(matches!(record.outcome, Outcome::Output(_)));
        visited += 1;
        Ok(ControlFlow::Continue(()))
    })?;
    let visit_seconds = start.elapsed().as_secs_f64();
    assert_eq!(visited, count);
    let mut parquet_bytes = 0;
    for sequence in 0..done.shards {
        parquet_bytes += fs::metadata(
            store
                .shard(&done.id, sequence)?
                .ok_or("missing shard")?
                .path,
        )?
        .len();
    }
    let catalog_bytes = fs::metadata(directory.path().join("generation/catalog.sqlite3"))?.len();
    println!(
        "{}",
        json!({
            "mode":mode,"records":count,"batch_size":batch_size,"shards":done.shards,
            "pipeline_seconds":first_seconds+resume_seconds,"records_per_second":count as f64/(first_seconds+resume_seconds),
            "mock_seconds":mock.mock_time.as_secs_f64(),"mock_payload_bytes":mock.payload.len(),
            "paused_records":paused.produced,"resumed_calls":mock.calls-before,
            "resume_first_commit_ms": first_resumed.map(|seconds|seconds*1000.0),
            "inspection_records_per_second":visited as f64/visit_seconds,"parquet_bytes":parquet_bytes,
            "catalog_bytes":catalog_bytes,"peak_rss_mib":peak_rss_mib(),
        })
    );
    Ok(())
}
