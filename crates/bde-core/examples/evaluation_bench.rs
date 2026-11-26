//! Isolated evaluation storage benchmark with a deterministic evaluator.
#[path = "../tests/support/mod.rs"]
mod support;

use bde_core::{
    dataset::{ImportSpec, LicenseStatus, Source, Store},
    evaluation::{
        Chunk, Criterion, Error, EvaluationStore, Evaluator, EvaluatorIdentity, Label, Policy,
        ResultRow, Selection,
    },
    processing::{Policy as ProcessingPolicy, Processor},
};
use serde_json::json;
use std::{
    error::Error as StdError,
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    ops::ControlFlow,
    time::Instant,
};

struct Mock {
    identity: EvaluatorIdentity,
    calls: usize,
}

impl Evaluator for Mock {
    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }
    fn evaluate(&mut self, _: &Policy, chunks: &[Chunk<'_>]) -> Result<Vec<ResultRow>, Error> {
        self.calls += chunks.len();
        chunks
            .iter()
            .map(|chunk| {
                let reply = json!({"chunk_id":chunk.id,"outcome":{"scores":[
                    {"criterion":"clarity","value":4.5},{"criterion":"structure","value":3.5}
                ]}});
                ResultRow::parse_json(&serde_json::to_vec(&reply)?)
            })
            .collect()
    }
}

fn peak_rss_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<f64>().ok()? / 1024.0)
}

fn main() -> Result<(), Box<dyn StdError>> {
    let count = std::env::args()
        .nth(1)
        .map_or(Ok(65536), |value| value.parse::<usize>())?;
    if count < 64 {
        return Err("use at least 64 rows".into());
    }
    let directory = support::private_tempdir_builder().tempdir_in(".")?;
    let path = directory.path().join("fixture.jsonl");
    let mut file = BufWriter::new(File::create(&path)?);
    for index in 0..count {
        writeln!(
            file,
            "{}",
            json!({"text":format!("Isolated observation {index}. {}", "Field notes record moss, stream width and cloud cover. ".repeat(12))})
        )?;
    }
    file.flush()?;
    let mut source = Store::open(directory.path())?;
    let import = source.stage(ImportSpec {
        source: Source::Local { path },
        dataset: "isolated-evaluation-benchmark".into(),
        revision: Some("1".into()),
        license: None,
        license_status: LicenseStatus::Unknown,
    })?;
    source.resume(&import.id, |_| ControlFlow::Continue(()))?;
    let mut processor = Processor::open(directory.path())?;
    let chunks = processor.run(
        &source,
        &import.id,
        &ProcessingPolicy {
            near_distance: 0,
            ..ProcessingPolicy::default()
        },
        None,
        4,
        |_| ControlFlow::Continue(()),
    )?;
    assert_eq!(chunks.chunks, count as u64);

    let policy = Policy {
        criteria: ["clarity", "structure"]
            .into_iter()
            .map(|id| Criterion {
                id: id.into(),
                instruction: "Score the test fixture".into(),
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
    };
    let mut mock = Mock {
        identity: EvaluatorIdentity {
            implementation: "deterministic_json_fixture".into(),
            model: "mock".into(),
            revision: "1".into(),
            configuration: json!({"criteria":2}),
        },
        calls: 0,
    };
    let mut store = EvaluationStore::open(directory.path())?;
    let start = Instant::now();
    let paused = store.run(&processor, &chunks.id, &policy, 32, &mut mock, |job| {
        if job.scored >= count as u64 / 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })?;
    let initial_seconds = start.elapsed().as_secs_f64();
    drop(store);
    let before = mock.calls;
    let restart = Instant::now();
    let mut store = EvaluationStore::open(directory.path())?;
    let mut first_commit_seconds = None;
    let done = store.run(&processor, &chunks.id, &policy, 32, &mut mock, |job| {
        if job.scored > paused.scored && first_commit_seconds.is_none() {
            first_commit_seconds = Some(restart.elapsed().as_secs_f64());
        }
        ControlFlow::Continue(())
    })?;
    let resume_seconds = restart.elapsed().as_secs_f64();
    assert_eq!(done.scored, count as u64);
    assert_eq!(mock.calls, count);
    let selection = Selection {
        minimums: [("clarity".into(), 4.0), ("structure".into(), 3.0)].into(),
    };
    let start = Instant::now();
    let mut selected = 0;
    store.visit(&done.id, Some(&selection), |_| {
        selected += 1;
        Ok(ControlFlow::Continue(()))
    })?;
    let select_seconds = start.elapsed().as_secs_f64();
    assert_eq!(selected, count);
    let reply = br#"{"chunk_id":"fixture","outcome":{"scores":[{"criterion":"clarity","value":4.5},{"criterion":"structure","value":3.5}]}}"#;
    let start = Instant::now();
    let parsed = 500_000;
    for _ in 0..parsed {
        black_box(ResultRow::parse_json(black_box(reply))?);
    }
    let parse_seconds = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "chunks":done.scored, "batch_size":32, "initial_seconds":initial_seconds,
            "resume_seconds":resume_seconds, "chunks_per_second":count as f64 /(initial_seconds+resume_seconds),
            "committed_before_pause":paused.scored, "resumed_calls":mock.calls-before,
            "resume_to_first_commit_ms":first_commit_seconds.map(|seconds| seconds*1000.0),
            "selection_rows_per_second":selected as f64/select_seconds,
            "parsing_rows_per_second":parsed as f64/parse_seconds,
            "whole_process_peak_rss_mib":peak_rss_mib(),
        })
    );
    Ok(())
}
