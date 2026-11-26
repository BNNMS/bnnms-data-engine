use bde_core::config::{self, Overrides};
use bde_core::corpus::{self, Catalog, CorpusPlan, Validation};
use bde_core::dataset::{ImportSpec, LicenseStatus, Source, Store};
use bde_core::evaluation::{self, EvaluationStore, Selection, TeacherEvaluator};
use bde_core::export::{self, Format};
use bde_core::generation::{self, GenerationStore, TeacherGenerator};
use bde_core::processing::{Policy, Processor};
use serde_json::json;
use std::{
    env,
    error::Error,
    ffi::OsString,
    io::{self, Write},
    ops::ControlFlow,
    path::PathBuf,
    process::ExitCode,
};

const HELP: &str = "\
Usage: bde <init|doctor|config|ingest|clean|score|select|generate|verify|compose|versions|audit|export|check-export|resume|inspect> [options]
  init       Write a starter TOML file
  doctor     Report host inventory and check the Python worker
  config     Validate and display the effective configuration
  ingest     Import JSONL (--local PATH or --remote URL --sha256 HEX, plus --dataset NAME)
  clean      Process or resume an imported dataset (--id IMPORT_ID)
  score      Evaluate or resume chunks (--id PROCESSING_ID --policy PATH --model-options PATH)
  select     Stream scores matching a selection policy (--evaluation-id ID --policy PATH)
  generate   Run or resume a synthetic job (--policy PATH --model-options PATH)
  verify     Run deterministic verification (--policy PATH)
  compose    Build an immutable corpus version (--policy PATH)
  versions   Stream finalized versions (--name NAME)
  audit      Verify manifest and shard hashes (--corpus-id VERSION)
  export     Export a finalized corpus (--corpus-id VERSION --format FORMAT --output DIR)
  check-export  Check a published bundle offline (--output DIR)
  resume     Continue a staged import (--id ID)
  inspect    Show import (--id ID), processing (--processing-id ID), evaluation (--evaluation-id ID), or generation (--generation-id ID) metadata

Evaluation options:
  --model-options PATH      TOML teacher settings
  --batch-size N            Evaluation checkpoint batch size (default 8)
  --evaluation-id ID        Evaluation job for inspect or select
  --generation-id ID        Synthetic generation job for inspect
  --verification-id ID      Read a verification job
  --composition-id ID       Read a composition checkpoint
  --corpus-id VERSION       Read or audit a finalized corpus version
  --records                 Stream committed results or manifest references
  --shards                  Stream a finalized corpus version's shard checksums
  --format FORMAT           Export format (jsonl or parquet)
  --output DIR              Export or inspection destination

Processing options:
  --policy PATH             TOML policy for clean, score, select or generate
  --tokenizer PATH          Local Hugging Face tokenizer JSON

Ingestion options and metadata:
  --max-remote-bytes N  Lower the 16 GiB remote response limit (0 permits cached imports only)
  --revision REV            Source dataset revision
  --license LICENSE         License declaration from the source
  --incompatible-license    Mark the license incompatible with intended use

Options:
  --config PATH             Configuration file (default bde.toml)
  --data-dir PATH           Override the data directory
  --cpu-threads N           Override CPU parallelism
  --python PATH             Override the Python executable
  --worker-timeout-ms N     Override the worker deadline
  --json                    Emit machine-readable output
  -h, --help                Show this help
  -V, --version             Show BDE version";

#[derive(Default)]
struct Options {
    config: Option<PathBuf>,
    overrides: Overrides,
    json: bool,
    dataset: DatasetOptions,
    policy: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    processing_id: Option<String>,
    evaluation_id: Option<String>,
    generation_id: Option<String>,
    verification_id: Option<String>,
    composition_id: Option<String>,
    corpus_id: Option<String>,
    name: Option<String>,
    model_options: Option<PathBuf>,
    batch_size: Option<usize>,
    records: bool,
    shards: bool,
    format: Option<Format>,
    output: Option<PathBuf>,
}

#[derive(Default)]
struct DatasetOptions {
    local: Option<PathBuf>,
    remote: Option<String>,
    max_remote_bytes: Option<u64>,
    checksum: Option<String>,
    dataset: Option<String>,
    revision: Option<String>,
    license: Option<String>,
    incompatible: bool,
    id: Option<String>,
}

impl DatasetOptions {
    fn has_import_fields(&self) -> bool {
        self.local.is_some()
            || self.remote.is_some()
            || self.max_remote_bytes.is_some()
            || self.checksum.is_some()
            || self.dataset.is_some()
            || self.revision.is_some()
            || self.license.is_some()
            || self.incompatible
    }

    fn into_spec(self) -> Result<ImportSpec, Box<dyn Error>> {
        let source = match (self.local, self.remote, self.checksum) {
            (Some(path), None, None) => Source::Local { path },
            (None, Some(url), Some(sha256)) => Source::Remote { url, sha256 },
            _ => return Err("provide --local PATH or --remote URL with --sha256 HEX".into()),
        };
        let license_status = if self.incompatible {
            LicenseStatus::Incompatible
        } else if self.license.is_some() {
            LicenseStatus::Declared
        } else {
            LicenseStatus::Unknown
        };
        Ok(ImportSpec {
            source,
            dataset: self.dataset.ok_or("ingest requires --dataset NAME")?,
            revision: self.revision,
            license: self.license,
            license_status,
        })
    }
}

fn parse(args: impl Iterator<Item = OsString>) -> Result<Options, Box<dyn Error>> {
    let mut args = args;
    let mut options = Options::default();
    while let Some(flag) = args.next() {
        let value = || format!("missing value for {}", flag.to_string_lossy());
        let string = |args: &mut dyn Iterator<Item = OsString>| -> Result<String, Box<dyn Error>> {
            args.next()
                .ok_or_else(value)?
                .into_string()
                .map_err(|_| "option value must be UTF-8".into())
        };
        match flag.to_str() {
            Some("--format") => options.format = Some(string(&mut args)?.parse()?),
            Some("--output") => options.output = Some(args.next().ok_or_else(value)?.into()),
            Some("--shards") => options.shards = true,
            Some("--records") => options.records = true,
            Some("--verification-id") => options.verification_id = Some(string(&mut args)?),
            Some("--composition-id") => options.composition_id = Some(string(&mut args)?),
            Some("--corpus-id") => options.corpus_id = Some(string(&mut args)?),
            Some("--name") => options.name = Some(string(&mut args)?),
            Some("--generation-id") => options.generation_id = Some(string(&mut args)?),
            Some("--evaluation-id") => options.evaluation_id = Some(string(&mut args)?),
            Some("--model-options") => {
                options.model_options = Some(args.next().ok_or_else(value)?.into())
            }
            Some("--batch-size") => options.batch_size = Some(string(&mut args)?.parse()?),
            Some("--policy") => options.policy = Some(args.next().ok_or_else(value)?.into()),
            Some("--tokenizer") => options.tokenizer = Some(args.next().ok_or_else(value)?.into()),
            Some("--processing-id") => options.processing_id = Some(string(&mut args)?),
            Some("--local") => options.dataset.local = Some(args.next().ok_or_else(value)?.into()),
            Some("--remote") => options.dataset.remote = Some(string(&mut args)?),
            Some("--max-remote-bytes") => {
                options.dataset.max_remote_bytes = Some(string(&mut args)?.parse()?)
            }
            Some("--sha256") => options.dataset.checksum = Some(string(&mut args)?),
            Some("--dataset") => options.dataset.dataset = Some(string(&mut args)?),
            Some("--revision") => options.dataset.revision = Some(string(&mut args)?),
            Some("--license") => options.dataset.license = Some(string(&mut args)?),
            Some("--incompatible-license") => options.dataset.incompatible = true,
            Some("--id") => options.dataset.id = Some(string(&mut args)?),
            Some("--json") => options.json = true,
            Some("--config") => options.config = Some(args.next().ok_or_else(value)?.into()),
            Some("--data-dir") => {
                options.overrides.data_dir = Some(args.next().ok_or_else(value)?.into())
            }
            Some("--python") => {
                options.overrides.python = Some(args.next().ok_or_else(value)?.into())
            }
            Some("--cpu-threads") => {
                options.overrides.cpu_threads = Some(
                    args.next()
                        .ok_or_else(value)?
                        .to_str()
                        .ok_or("invalid thread count")?
                        .parse()?,
                )
            }
            Some("--worker-timeout-ms") => {
                options.overrides.timeout_ms = Some(
                    args.next()
                        .ok_or_else(value)?
                        .to_str()
                        .ok_or("invalid timeout")?
                        .parse()?,
                )
            }
            _ => return Err("unknown option; see bde --help".into()),
        }
    }
    Ok(options)
}

fn log(level: &str, event: &str, message: &str) {
    let _ = writeln!(
        io::stderr().lock(),
        "{}",
        json!({
            "level": level, "event": event, "message": message,
        })
    );
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let command = args.next();
    let Some(command) = command.as_ref().and_then(|arg| arg.to_str()) else {
        println!("{HELP}");
        return Ok(ExitCode::FAILURE);
    };
    let args: Vec<_> = args.collect();
    if matches!(command, "-h" | "--help") || args.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(command, "-V" | "--version") && args.is_empty() {
        println!("bde {}", env!("CARGO_PKG_VERSION"));
        return Ok(ExitCode::SUCCESS);
    }
    if !matches!(
        command,
        "init"
            | "doctor"
            | "config"
            | "ingest"
            | "clean"
            | "score"
            | "select"
            | "generate"
            | "verify"
            | "compose"
            | "versions"
            | "audit"
            | "export"
            | "check-export"
            | "resume"
            | "inspect"
    ) {
        return Err("unknown command; see bde --help".into());
    }
    let options = parse(args.into_iter())?;
    if matches!(command, "export" | "check-export")
        || options.format.is_some()
        || options.output.is_some()
    {
        return export_command(command, options);
    }

    if matches!(command, "verify" | "compose" | "versions" | "audit")
        || options.verification_id.is_some()
        || options.composition_id.is_some()
        || options.corpus_id.is_some()
        || options.name.is_some()
        || options.shards
    {
        return corpus_command(command, options);
    }

    if command != "ingest" && options.dataset.has_import_fields() {
        return Err("source and metadata options require ingest".into());
    }
    if !matches!(command, "clean" | "score" | "resume" | "inspect") && options.dataset.id.is_some()
    {
        return Err("--id requires clean, score, inspect or resume".into());
    }
    if !matches!(command, "clean" | "score" | "select" | "generate") && options.policy.is_some() {
        return Err("--policy requires clean, score, select or generate".into());
    }
    if command != "clean" && options.tokenizer.is_some() {
        return Err("--tokenizer requires clean".into());
    }
    if !matches!(command, "score" | "generate") && options.model_options.is_some() {
        return Err("--model-options requires score or generate".into());
    }
    if command != "score" && options.batch_size.is_some() {
        return Err("--batch-size requires score".into());
    }
    if options.generation_id.is_some()
        && (command != "inspect"
            || options.evaluation_id.is_some()
            || options.processing_id.is_some()
            || options.dataset.id.is_some())
    {
        return Err("--generation-id requires inspect and is exclusive with other IDs".into());
    }
    if options.evaluation_id.is_some()
        && (!matches!(command, "inspect" | "select")
            || options.processing_id.is_some()
            || options.dataset.id.is_some())
    {
        return Err(
            "--evaluation-id requires inspect or select and is exclusive with other IDs".into(),
        );
    }
    if options.processing_id.is_some() && (command != "inspect" || options.dataset.id.is_some()) {
        return Err("--processing-id requires inspect and is exclusive with --id".into());
    }
    if options.records
        && (command != "inspect"
            || (options.evaluation_id.is_none() && options.generation_id.is_none()))
    {
        return Err("--records requires inspection of an evaluation or generation job".into());
    }
    if command == "init" {
        let overrides = &options.overrides;
        if overrides.cpu_threads.is_some()
            || overrides.data_dir.is_some()
            || overrides.python.is_some()
            || overrides.timeout_ms.is_some()
        {
            return Err("init accepts only --config and --json".into());
        }
        let path = options
            .config
            .unwrap_or_else(|| config::DEFAULT_FILE.into());
        config::init(&path)?;
        if options.json {
            println!("{}", json!({"config": path}));
        } else {
            println!("Created {}", path.display());
        }
        log("info", "config_created", "Starter configuration created");
        return Ok(ExitCode::SUCCESS);
    }

    let config = config::load(options.config.as_deref(), options.overrides)?;
    if options.records
        && let Some(id) = &options.generation_id
    {
        let store = GenerationStore::open_read_only(&config.data_dir)?;
        let mut stdout = io::BufWriter::new(io::stdout().lock());
        store.visit(id, |record| {
            serde_json::to_writer(&mut stdout, &record)?;
            writeln!(stdout)?;
            Ok(ControlFlow::Continue(()))
        })?;
        stdout.flush()?;
        return Ok(ExitCode::SUCCESS);
    }
    if command == "select" || options.records {
        let id = options
            .evaluation_id
            .ok_or("select requires --evaluation-id ID")?;
        let policy = if command == "select" {
            Some(Selection::load(
                &options.policy.ok_or("select requires --policy PATH")?,
            )?)
        } else {
            None
        };
        let store = EvaluationStore::open_read_only(&config.data_dir)?;
        let mut stdout = io::BufWriter::new(io::stdout().lock());
        store.visit(&id, policy.as_ref(), |record| {
            serde_json::to_writer(&mut stdout, &record)?;
            writeln!(stdout)?;
            Ok(ControlFlow::Continue(()))
        })?;
        stdout.flush()?;
        return Ok(ExitCode::SUCCESS);
    }
    let mut status = ExitCode::SUCCESS;
    let result = if command == "config" {
        serde_json::to_value(&config)?
    } else if let Some(id) = options.generation_id {
        serde_json::to_value(GenerationStore::open_read_only(&config.data_dir)?.inspect(&id)?)?
    } else if command == "generate" {
        let policy =
            generation::Policy::load(&options.policy.ok_or("generate requires --policy PATH")?)?;
        let model = TeacherGenerator::load_options(
            &options
                .model_options
                .ok_or("generate requires --model-options PATH")?,
        )?;
        let mut store = GenerationStore::open(&config.data_dir)?;
        let mut generator = TeacherGenerator::load(config.worker, model)?;
        if std::env::var_os("BDE_GENERATION_DIAGNOSTICS").is_some_and(|value| value == "1") {
            generator.enable_output_diagnostics();
        }
        let result = store.run(&policy, &mut generator, |job| {
            let _ = writeln!(io::stderr().lock(), "{}", json!({
                "level": "info", "event": "generation_checkpoint", "id": job.id, "produced": job.produced,
                "errors": job.errors, "total": job.total, "shards": job.shards,
            }));
            ControlFlow::Continue(())
        });
        let shutdown = generator.finish();
        let job = result?;
        shutdown?;
        serde_json::to_value(job)?
    } else if let Some(id) = options.evaluation_id {
        serde_json::to_value(EvaluationStore::open_read_only(&config.data_dir)?.inspect(&id)?)?
    } else if command == "score" {
        let id = options
            .dataset
            .id
            .ok_or("score requires --id PROCESSING_ID")?;
        let policy =
            evaluation::Policy::load(&options.policy.ok_or("score requires --policy PATH")?)?;
        let model = TeacherEvaluator::load_options(
            &options
                .model_options
                .ok_or("score requires --model-options PATH")?,
        )?;
        let processor = Processor::open_read_only(&config.data_dir)?;
        if !processor.inspect(&id)?.complete {
            return Err("processing job must be complete".into());
        }
        let mut store = EvaluationStore::open(&config.data_dir)?;
        let mut evaluator = TeacherEvaluator::load(config.worker, model)?;
        let evaluation = store.run(&processor, &id, &policy, options.batch_size.unwrap_or(8), &mut evaluator, |job| {
            let _ = writeln!(io::stderr().lock(), "{}", json!({
                "level": "info", "event": "evaluation_checkpoint", "id": job.id,
                "next_shard": job.next_shard, "next_row": job.next_row, "scored": job.scored,
                "errors": job.errors,
            }));
            ControlFlow::Continue(())
        });
        let shutdown = evaluator.finish();
        let job = evaluation?;
        shutdown?;
        serde_json::to_value(job)?
    } else if let Some(id) = options.processing_id {
        serde_json::to_value(Processor::open_read_only(&config.data_dir)?.inspect(&id)?)?
    } else if command == "clean" {
        let id = options.dataset.id.ok_or("clean requires --id IMPORT_ID")?;
        let policy = options
            .policy
            .as_deref()
            .map(Policy::load)
            .transpose()?
            .unwrap_or_default();
        let source = Store::open_read_only(&config.data_dir)?;
        let mut processor = Processor::open(&config.data_dir)?;
        let job = processor.run(
            &source,
            &id,
            &policy,
            options.tokenizer.as_deref(),
            config.cpu_threads,
            |job| {
                let _ = writeln!(
                    io::stderr().lock(),
                    "{}",
                    json!({
                        "level": "info", "event": "processing_checkpoint", "id": job.id,
                        "next_shard": job.next_shard, "input_shards": job.input_shards,
                        "documents": job.documents, "chunks": job.chunks,
                    })
                );
                ControlFlow::Continue(())
            },
        )?;
        serde_json::to_value(job)?
    } else if matches!(command, "ingest" | "resume" | "inspect") {
        serde_json::to_value(dataset_command(command, &config.data_dir, options.dataset)?)?
    } else {
        let diagnostic = bde_core::doctor(&config);
        if let Some(error) = &diagnostic.worker_error {
            log("error", "worker_check_failed", error);
            status = ExitCode::FAILURE;
        } else {
            log(
                "info",
                "worker_check_passed",
                "Worker negotiated, responded, and shut down",
            );
        }
        serde_json::to_value(diagnostic)?
    };
    let mut stdout = io::stdout().lock();
    if options.json {
        serde_json::to_writer(&mut stdout, &result)?;
    } else {
        serde_json::to_writer_pretty(&mut stdout, &result)?;
    }
    writeln!(stdout)?;
    Ok(status)
}

fn export_command(command: &str, options: Options) -> Result<ExitCode, Box<dyn Error>> {
    if options.dataset.has_import_fields()
        || options.dataset.id.is_some()
        || options.policy.is_some()
        || options.tokenizer.is_some()
        || options.model_options.is_some()
        || options.batch_size.is_some()
        || options.processing_id.is_some()
        || options.generation_id.is_some()
        || options.evaluation_id.is_some()
        || options.verification_id.is_some()
        || options.composition_id.is_some()
        || options.name.is_some()
        || options.records
        || options.shards
        || options.overrides.cpu_threads.is_some()
        || options.overrides.python.is_some()
        || options.overrides.timeout_ms.is_some()
    {
        return Err("unsupported option for export command".into());
    }
    let output = options.output.ok_or("export requires --output DIR")?;
    let bundle = match (command, options.corpus_id, options.format) {
        ("export", Some(version), Some(format)) => {
            let config = config::load(options.config.as_deref(), options.overrides)?;
            let catalog = Catalog::open_read_only(&config.data_dir)?;
            export::write_bundle(&catalog, &version, format, &output)?
        }
        ("check-export", None, None)
            if options.config.is_none() && options.overrides.data_dir.is_none() =>
        {
            export::check_bundle(&output)?
        }
        _ => return Err("invalid export options; see bde --help".into()),
    };
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    print_value(&mut stdout, &bundle, options.json)?;
    stdout.flush()?;
    Ok(ExitCode::SUCCESS)
}

fn corpus_command(command: &str, options: Options) -> Result<ExitCode, Box<dyn Error>> {
    if options.dataset.has_import_fields()
        || options.dataset.id.is_some()
        || options.evaluation_id.is_some()
        || options.generation_id.is_some()
        || options.processing_id.is_some()
        || options.tokenizer.is_some()
        || options.model_options.is_some()
        || options.batch_size.is_some()
        || options.overrides.cpu_threads.is_some()
        || options.overrides.python.is_some()
        || options.overrides.timeout_ms.is_some()
    {
        return Err("unsupported option for corpus or verification command".into());
    }
    let ids = [
        options.verification_id.as_deref(),
        options.composition_id.as_deref(),
        options.corpus_id.as_deref(),
    ];
    let count = ids.iter().flatten().count();
    if options.shards && (command != "inspect" || options.corpus_id.is_none() || options.records) {
        return Err("--shards requires inspect --corpus-id and is exclusive with --records".into());
    }
    let valid = match command {
        "verify" | "compose" => {
            count == 0 && options.name.is_none() && !options.records && options.policy.is_some()
        }
        "inspect" => {
            count == 1
                && options.name.is_none()
                && options.policy.is_none()
                && (!options.records || options.composition_id.is_none())
        }
        "audit" => {
            count == 1
                && options.corpus_id.is_some()
                && options.name.is_none()
                && options.policy.is_none()
                && !options.records
        }
        "versions" => {
            count == 0 && options.name.is_some() && options.policy.is_none() && !options.records
        }
        _ => false,
    };
    if !valid {
        return Err("invalid corpus or verification options; see bde --help".into());
    }
    let config = config::load(options.config.as_deref(), options.overrides)?;
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    if command == "verify" || command == "compose" {
        let mut catalog = Catalog::open(&config.data_dir)?;
        let policy = options.policy.as_deref().expect("checked policy");
        if command == "verify" {
            let job=catalog.verify(&Validation::load(policy)?, &mut [], |job| {
                progress_event(json!({"event":"verification_checkpoint","id":job.id,"next_shard":job.next_shard,"shards":job.shards}));
                ControlFlow::Continue(())
            })?;
            print_value(&mut stdout, &job, options.json)?;
        } else {
            let build=catalog.compose(&CorpusPlan::load(policy)?, |build| {
                progress_event(json!({"event":"composition_checkpoint","id":build.id,"source":build.next_source,
                    "shard":build.next_shard,"selected":build.statistics.selected,"version":build.version}));
                ControlFlow::Continue(())
            })?;
            print_value(&mut stdout, &build, options.json)?;
        }
    } else {
        let catalog = Catalog::open_read_only(&config.data_dir)?;
        match (command, ids, options.records) {
            ("versions", _, _) => catalog
                .visit_versions(options.name.as_deref().expect("checked name"), |row| {
                    json_line(&mut stdout, &row)
                })?,
            ("audit", [_, _, Some(id)], _) => {
                print_value(&mut stdout, &catalog.audit(id)?, options.json)?
            }
            ("inspect", [Some(id), _, _], true) => {
                catalog.visit_findings(id, |row| json_line(&mut stdout, &row))?
            }
            ("inspect", [Some(id), _, _], false) => {
                print_value(&mut stdout, &catalog.verification(id)?, options.json)?
            }
            ("inspect", [_, Some(id), _], false) => {
                print_value(&mut stdout, &catalog.composition(id)?, options.json)?
            }
            ("inspect", [_, _, Some(id)], false) if options.shards => {
                catalog.visit_shards(id, |row| json_line(&mut stdout, &row))?
            }
            ("inspect", [_, _, Some(id)], true) => {
                catalog.visit_references(id, |row| json_line(&mut stdout, &row))?
            }
            ("inspect", [_, _, Some(id)], false) => {
                print_value(&mut stdout, &catalog.manifest(id)?, options.json)?
            }
            _ => unreachable!("checked corpus command"),
        }
    }
    stdout.flush()?;
    Ok(ExitCode::SUCCESS)
}

fn json_line(
    output: &mut impl Write,
    row: &impl serde::Serialize,
) -> Result<ControlFlow<()>, corpus::Error> {
    serde_json::to_writer(&mut *output, row)?;
    writeln!(output)?;
    Ok(ControlFlow::Continue(()))
}

fn print_value(
    output: &mut impl Write,
    row: &impl serde::Serialize,
    compact: bool,
) -> Result<(), Box<dyn Error>> {
    if compact {
        serde_json::to_writer(&mut *output, row)?;
    } else {
        serde_json::to_writer_pretty(&mut *output, row)?;
    }
    writeln!(output)?;
    Ok(())
}

fn progress_event(event: serde_json::Value) {
    let _ = writeln!(io::stderr().lock(), "{event}");
}

fn dataset_command(
    command: &str,
    root: &std::path::Path,
    options: DatasetOptions,
) -> Result<bde_core::dataset::Import, Box<dyn Error>> {
    if command == "inspect" {
        let id = options.id.ok_or("inspect requires --id ID")?;
        return Ok(Store::open_read_only(root)?.inspect(&id)?);
    }
    let mut store = Store::open(root)?;
    let staged = if command == "ingest" {
        if let Some(limit) = options.max_remote_bytes {
            if options.remote.is_none() {
                return Err("--max-remote-bytes requires --remote".into());
            }
            store.stage_with_remote_limit(options.into_spec()?, limit)?
        } else {
            store.stage(options.into_spec()?)?
        }
    } else {
        store.inspect(&options.id.ok_or("resume requires --id ID")?)?
    };
    dataset_event("info", "ingestion_started", &staged);
    match staged.spec.license_status {
        LicenseStatus::Unknown => dataset_event("warn", "license_unknown", &staged),
        LicenseStatus::Incompatible => dataset_event("warn", "license_incompatible", &staged),
        LicenseStatus::Declared => (),
    }
    let completed = store.resume(&staged.id, |checkpoint| {
        dataset_event("info", "ingestion_checkpoint", checkpoint);
        ControlFlow::Continue(())
    })?;
    dataset_event("info", "ingestion_completed", &completed);
    Ok(completed)
}

fn dataset_event(level: &str, event: &str, import: &bde_core::dataset::Import) {
    let _ = writeln!(
        io::stderr().lock(),
        "{}",
        json!({
            "level": level, "event": event, "id": import.id, "rows": import.rows,
            "byte_offset": import.byte_offset, "source_bytes": import.source_bytes,
        })
    );
}

fn main() -> ExitCode {
    run().unwrap_or_else(|error| {
        log("error", "command_failed", &error.to_string());
        ExitCode::FAILURE
    })
}
