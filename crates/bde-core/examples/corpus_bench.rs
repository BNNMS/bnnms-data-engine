//! Benchmark verification, composition, manifest finalization and audit on isolated data.
#[path = "../tests/support/mod.rs"]
mod support;

use bde_core::{
    corpus::{Catalog, CorpusPlan, CorpusSource, Source, Status, Validation},
    dataset::{ImportSpec, LicenseStatus, Source as LocalSource, Store},
    evaluation::Selection,
    processing::{Policy, Processor},
};
use serde_json::json;
use std::{
    error::Error,
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    ops::ControlFlow,
    time::Instant,
};

fn peak_rss_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<f64>().ok()? / 1024.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let count = std::env::args()
        .nth(1)
        .map_or(Ok(32768), |value| value.parse::<u64>())?;
    if count < 8192 {
        return Err("provide at least 8192 rows to measure resume".into());
    }
    let root = support::private_tempdir_builder().tempdir_in(".")?;
    let path = root.path().join("isolated.jsonl");
    let mut file = BufWriter::new(File::create(&path)?);
    for row in 0..count {
        writeln!(
            file,
            "{}",
            json!({"text": format!("Isolated observation {row}. {}", "A fictional shoreline appears in this non-training fixture. ".repeat(8))})
        )?;
    }
    file.flush()?;
    let mut source = Store::open(root.path())?;
    let import = source.stage(ImportSpec {
        source: LocalSource::Local { path },
        dataset: "corpus_benchmark_fixture".into(),
        revision: Some("1".into()),
        license: Some("fixture license".into()),
        license_status: LicenseStatus::Declared,
    })?;
    source.resume(&import.id, |_| ControlFlow::Continue(()))?;
    let mut processor = Processor::open(root.path())?;
    let chunks = processor.run(
        &source,
        &import.id,
        &Policy {
            near_distance: 0,
            ..Policy::default()
        },
        None,
        4,
        |_| ControlFlow::Continue(()),
    )?;
    assert_eq!(chunks.chunks, count);
    let mut catalog = Catalog::open(root.path())?;
    let source = Source::Chunks { id: chunks.id };
    let start = Instant::now();
    let verification = catalog.verify(
        &Validation {
            source: source.clone(),
            exact_duplicates: true,
        },
        &mut [],
        |_| ControlFlow::Continue(()),
    )?;
    let verify_seconds = start.elapsed().as_secs_f64();
    let plan = CorpusPlan {
        name: "isolated_benchmark".into(),
        parent: None,
        require_declared_license: true,
        sources: vec![CorpusSource {
            source,
            verification: Some(verification.id),
            evaluation: None,
            selection: Selection::default(),
            allowed_statuses: vec![Status::Unverified],
        }],
    };
    let start = Instant::now();
    let paused = catalog.compose(&plan, |build| {
        if build.statistics.selected >= count / 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })?;
    let initial = start.elapsed().as_secs_f64();
    assert!(paused.version.is_none());
    drop(catalog);
    let start = Instant::now();
    let mut catalog = Catalog::open(root.path())?;
    let mut first_commit = None;
    let mut finalization_start = None;
    let mut finalize_ms = None;
    let result = catalog.compose(&plan, |build| {
        if build.statistics.selected > paused.statistics.selected && first_commit.is_none() {
            first_commit = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        if build.next_source == plan.sources.len() && build.version.is_none() {
            finalization_start = Some(Instant::now());
        }
        if build.version.is_some() {
            finalize_ms = finalization_start.map(|time| time.elapsed().as_secs_f64() * 1000.0);
        }
        ControlFlow::Continue(())
    })?;
    let resume = start.elapsed().as_secs_f64();
    assert_eq!(result.statistics.selected, count);
    let version = result.version.ok_or("missing version")?;
    let start = Instant::now();
    for _ in 0..1000 {
        black_box(catalog.manifest(&version)?);
    }
    let summary_us = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let mut count_read = 0;
    catalog.visit_references(&version, |reference| {
        black_box(reference);
        count_read += 1;
        Ok(ControlFlow::Continue(()))
    })?;
    let read_seconds = start.elapsed().as_secs_f64();
    assert_eq!(count_read, count);
    let start = Instant::now();
    catalog.audit(&version)?;
    let audit_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{}",
        json!({
            "rows":count,"verification_seconds":verify_seconds,"verify_rows_per_second":count as f64/verify_seconds,
            "composition_seconds":initial+resume,"composition_rows_per_second":count as f64/(initial+resume),
            "rows_before_pause":paused.statistics.selected,"rows_resumed":count-paused.statistics.selected,
            "resume_first_commit_ms":first_commit,"manifest_finalize_ms":finalize_ms,
            "manifest_inspect_mean_us":summary_us,"reference_read_rows_per_second":count as f64/read_seconds,
            "audit_ms":audit_ms,"peak_rss_mib":peak_rss_mib(),
            "catalog_bytes":fs::metadata(root.path().join("corpus/catalog.sqlite3"))?.len(),
        })
    );
    Ok(())
}
