use super::{
    Error, Generator, GeneratorIdentity, MAX_BATCH, Origin, Outcome, Policy, Record, Reply,
    ReplyOutcome, Request, SCHEMA_VERSION, Source,
};
use crate::{dataset, processing::Processor};
use arrow_array::{
    Array, BooleanArray, RecordBatch, StringArray, UInt64Array, builder::StringBuilder,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

const SQL: &str = "
CREATE TABLE jobs (
    id TEXT PRIMARY KEY NOT NULL, spec TEXT NOT NULL, schema INTEGER NOT NULL,
    total INTEGER NOT NULL, source_shard INTEGER NOT NULL DEFAULT 0, source_row INTEGER NOT NULL DEFAULT 0,
    produced INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0,
    shards INTEGER NOT NULL DEFAULT 0, last_failure TEXT
);
CREATE TABLE shards (
    job TEXT NOT NULL REFERENCES jobs(id), sequence INTEGER NOT NULL,
    first_ordinal INTEGER NOT NULL, rows INTEGER NOT NULL, PRIMARY KEY(job,sequence)
) WITHOUT ROWID;
PRAGMA user_version=1;
";

#[derive(Debug, Serialize, Deserialize)]
pub struct Spec {
    pub generator: GeneratorIdentity,
    pub policy: Policy,
    pub prompt_version: u32,
}

#[derive(Debug, Serialize)]
pub struct Job {
    pub id: String,
    pub schema: u32,
    pub spec: Spec,
    pub total: u64,
    pub source_shard: u64,
    pub source_row: usize,
    pub produced: u64,
    pub errors: u64,
    pub shards: u64,
    pub last_failure: Option<String>,
    pub complete: bool,
}

#[derive(Debug, Serialize)]
pub struct Shard {
    pub sequence: u64,
    pub first_ordinal: u64,
    pub rows: u64,
    pub path: PathBuf,
}

pub struct GenerationStore {
    root: PathBuf,
    db: Connection,
}

impl GenerationStore {
    pub fn open(data_dir: &Path) -> Result<Self, Error> {
        let data_dir = dataset::durable_dir(data_dir)?;
        let root = data_dir.join("generation");
        dataset::private_dir_builder()
            .recursive(true)
            .create(&root)?;
        dataset::sync_dir(&data_dir)?;
        let mut db = dataset::open_catalog(&root.join("catalog.sqlite3"))?;
        db.busy_timeout(Duration::from_secs(30))?;
        db.pragma_update(None, "foreign_keys", true)?;
        db.pragma_update(None, "cache_size", -2048)?;
        db.pragma_update(None, "synchronous", "EXTRA")?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        match version(&tx)? {
            0 => tx.execute_batch(SQL)?,
            1 => (),
            version => return Err(Error::Schema(version)),
        }
        tx.commit()?;
        dataset::sync_dir(&root)?;
        Ok(Self { root, db })
    }

    pub fn open_read_only(data_dir: &Path) -> Result<Self, Error> {
        let root = data_dir.canonicalize()?.join("generation");
        let db = Connection::open_with_flags(
            root.join("catalog.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        db.busy_timeout(Duration::from_secs(30))?;
        db.pragma_update(None, "cache_size", -2048)?;
        let version = version(&db)?;
        if version != 1 {
            return Err(Error::Schema(version));
        }
        Ok(Self { root, db })
    }

    pub fn inspect(&self, id: &str) -> Result<Job, Error> {
        dataset::validate_id(id)?;
        let job = self.db.query_row(
            "SELECT spec,schema,total,source_shard,source_row,produced,errors,shards,last_failure FROM jobs WHERE id=?1",
            [id], |row| {
                let encoded: String = row.get(0)?;
                let spec = serde_json::from_str(&encoded).map_err(|error|
                    rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error)))?;
                let total = row.get(2)?;
                let produced: u64 = row.get(5)?;
                let errors: u64 = row.get(6)?;
                Ok(Job { id: id.into(), spec, schema: row.get(1)?, total, source_shard: row.get(3)?,
                    source_row: row.get(4)?, produced, errors, shards: row.get(7)?,
                    last_failure: row.get(8)?, complete: produced + errors == total })
            },
        ).optional()?.ok_or(Error::Unknown)?;
        if job.schema != SCHEMA_VERSION {
            return Err(Error::Schema(job.schema.into()));
        }
        Ok(job)
    }

    /// Find a published shard through the catalog. Orphan files remain invisible.
    pub fn shard(&self, id: &str, sequence: u64) -> Result<Option<Shard>, Error> {
        dataset::validate_id(id)?;
        let path = dataset::shard_path(&self.root.join(id), sequence);
        let shard = self
            .db
            .query_row(
                "SELECT first_ordinal,rows FROM shards WHERE job=?1 AND sequence=?2",
                params![id, sequence],
                |row| {
                    Ok(Shard {
                        sequence,
                        first_ordinal: row.get(0)?,
                        rows: row.get(1)?,
                        path,
                    })
                },
            )
            .optional()?;
        if let Some(shard) = &shard {
            fs::metadata(&shard.path)?;
        }
        Ok(shard)
    }

    /// Run or resume an immutable plan. The callback can pause at every durable batch.
    pub fn run(
        &mut self,
        policy: &Policy,
        generator: &mut impl Generator,
        mut progress: impl FnMut(&Job) -> ControlFlow<()>,
    ) -> Result<Job, Error> {
        policy.validate()?;
        generator.identity().validate()?;
        let (total, grounded) = match &policy.source {
            Source::Independent { tasks } => (tasks.iter().map(|task| task.count).sum(), None),
            Source::Grounded { processing_id, .. } => {
                let processor = Processor::open_read_only(
                    self.root.parent().expect("generation has data parent"),
                )?;
                let job = processor.inspect(processing_id)?;
                if !job.complete {
                    return Err(Error::Invalid("grounded processing job must be complete"));
                }
                (
                    job.chunks,
                    Some((processor, job.next_shard, job.chunk_schema)),
                )
            }
        };
        let spec = Spec {
            generator: generator.identity().clone(),
            policy: policy.clone(),
            prompt_version: 1,
        };
        let encoded = serde_json::to_string(&spec)?;
        let id = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(SCHEMA_VERSION, &spec))?)
        );
        let dir = self.root.join(&id);
        dataset::private_dir_builder()
            .recursive(true)
            .create(&dir)?;
        dataset::sync_dir(&self.root)?;
        let lock = dataset::private_file_options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("run.lock"))?;
        match lock.try_lock() {
            Ok(()) => (),
            Err(std::fs::TryLockError::WouldBlock) => return Err(Error::Busy),
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        self.db.execute(
            "INSERT OR IGNORE INTO jobs(id,spec,schema,total) VALUES (?1,?2,?3,?4)",
            params![id, encoded, SCHEMA_VERSION, total],
        )?;
        let mut job = self.inspect(&id)?;
        if job.total != total {
            return Err(Error::Invalid("generation source length changed"));
        }
        if progress(&job).is_break() || job.complete {
            return Ok(job);
        }
        match (&policy.source, grounded) {
            (Source::Independent { tasks }, None) => {
                let mut end = 0;
                for task in tasks {
                    let start = end;
                    end += task.count;
                    while job.produced + job.errors < end {
                        let first = job.produced + job.errors;
                        let limit = end.min(first + policy.parameters.batch_size as u64);
                        let requests = (first..limit)
                            .map(|ordinal| {
                                Ok(Request {
                                    id: format!("{id}:{ordinal}"),
                                    origin: Origin::Independent {
                                        task_id: task.id.clone(),
                                        item: ordinal - start,
                                    },
                                    prompt: policy.prompt(&task.instruction, None)?,
                                })
                            })
                            .collect::<Result<Vec<_>, Error>>()?;
                        self.commit(&mut job, requests, (0, 0), generator)?;
                        if progress(&job).is_break() {
                            return Ok(job);
                        }
                    }
                }
            }
            (
                Source::Grounded {
                    processing_id,
                    instruction,
                },
                Some((processor, shard_count, chunk_schema)),
            ) => {
                while job.source_shard < shard_count && !job.complete {
                    let sequence = job.source_shard;
                    let path = processor
                        .shard(processing_id, sequence)?
                        .ok_or(Error::Invalid("missing grounded shard"))?;
                    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
                    let metadata = reader.schema().metadata();
                    if metadata.get("bde.processing_id") != Some(processing_id)
                        || metadata
                            .get("bde.chunk_schema")
                            .and_then(|v| v.parse::<u32>().ok())
                            != Some(chunk_schema)
                    {
                        return Err(Error::Invalid("grounded shard provenance mismatch"));
                    }
                    let rows = usize::try_from(reader.metadata().file_metadata().num_rows())
                        .map_err(|_| Error::Invalid("invalid grounded shard row count"))?;
                    if rows == 0 {
                        self.db.execute(
                            "UPDATE jobs SET source_shard=source_shard+1 WHERE id=?1",
                            [&id],
                        )?;
                        job.source_shard += 1;
                        continue;
                    }
                    if job.source_row >= rows {
                        return Err(Error::Invalid("invalid grounded checkpoint"));
                    }
                    let projection = ProjectionMask::columns(
                        reader.parquet_schema(),
                        ["chunk_id", "text", "content_sha256"],
                    );
                    let reader = reader
                        .with_projection(projection)
                        .with_offset(job.source_row)
                        .with_batch_size(policy.parameters.batch_size)
                        .build()?;
                    for batch in reader {
                        let batch = batch?;
                        let ids = strings(&batch, "chunk_id")?;
                        let texts = strings(&batch, "text")?;
                        let hashes = strings(&batch, "content_sha256")?;
                        let first = job.produced + job.errors;
                        let requests = (0..batch.num_rows())
                            .map(|row| {
                                if digest(texts.value(row).as_bytes()) != hashes.value(row) {
                                    return Err(Error::Invalid(
                                        "grounded source content hash mismatch",
                                    ));
                                }
                                Ok(Request {
                                    id: format!("{id}:{}", first + row as u64),
                                    origin: Origin::Grounded {
                                        processing_id: processing_id.clone(),
                                        chunk_id: ids.value(row).into(),
                                        source_sha256: hashes.value(row).into(),
                                    },
                                    prompt: policy.prompt(instruction, Some(texts.value(row)))?,
                                })
                            })
                            .collect::<Result<Vec<_>, Error>>()?;
                        let position = job.source_row + batch.num_rows();
                        if position > rows {
                            return Err(Error::Invalid("grounded row count mismatch"));
                        }
                        let cursor = if position == rows {
                            (sequence + 1, 0)
                        } else {
                            (sequence, position)
                        };
                        self.commit(&mut job, requests, cursor, generator)?;
                        if progress(&job).is_break() {
                            return Ok(job);
                        }
                    }
                    if job.source_shard == sequence {
                        return Err(Error::Invalid("grounded row count mismatch"));
                    }
                }
            }
            _ => return Err(Error::Invalid("generation source mismatch")),
        }
        if !job.complete {
            return Err(Error::Invalid("generation source length mismatch"));
        }
        Ok(job)
    }

    fn note_failure(&self, id: &str, code: &str) -> Result<(), Error> {
        let code = if super::key(code) {
            code
        } else {
            "generator_failure"
        };
        self.db.execute(
            "UPDATE jobs SET last_failure=?2 WHERE id=?1",
            params![id, code],
        )?;
        Ok(())
    }

    fn commit(
        &mut self,
        job: &mut Job,
        requests: Vec<Request>,
        cursor: (u64, usize),
        generator: &mut impl Generator,
    ) -> Result<(), Error> {
        let first = job.produced + job.errors;
        if requests.is_empty() || first + requests.len() as u64 > job.total {
            return Err(Error::Invalid("generation source length mismatch"));
        }
        let replies = match generator.generate(&job.spec.policy.parameters, &requests) {
            Ok(replies) => replies,
            Err(error) => {
                let code = match &error {
                    Error::Inference(crate::inference::Error::Worker(
                        crate::worker::Error::Rejected { code },
                    )) => code,
                    _ => "generator_failure",
                };
                self.note_failure(&job.id, code)?;
                return Err(error);
            }
        };
        if replies.len() != requests.len()
            || replies
                .iter()
                .zip(&requests)
                .any(|(reply, request)| reply.request_id != request.id)
        {
            self.note_failure(&job.id, "misaligned_reply")?;
            return Err(Error::Misaligned);
        }
        let mut produced = job.produced;
        let mut errors = job.errors;
        let records = requests
            .into_iter()
            .zip(replies)
            .enumerate()
            .map(|(index, (request, reply))| {
                let record = record(
                    &job.spec.policy,
                    request,
                    reply,
                    first + index as u64,
                    generator,
                )?;
                match record.outcome {
                    Outcome::Output(_) => produced += 1,
                    Outcome::Error(_) => errors += 1,
                }
                Ok(record)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let batch = encode(job, &records)?;
        let dir = self.root.join(&job.id);
        let path = dataset::shard_path(&dir, job.shards);
        // The job lock owns this sequence throughout the file publish and catalog commit.
        dataset::documents::publish(&dir, &path, &batch)?;
        let tx = self.db.transaction()?;
        tx.execute(
            "INSERT INTO shards(job,sequence,first_ordinal,rows) VALUES (?1,?2,?3,?4)",
            params![job.id, job.shards, first, records.len()],
        )?;
        tx.execute("UPDATE jobs SET source_shard=?2,source_row=?3,produced=?4,errors=?5,shards=?6,last_failure=NULL WHERE id=?1",
            params![job.id,cursor.0,cursor.1,produced,errors,job.shards+1])?;
        tx.commit()?;
        job.source_shard = cursor.0;
        job.source_row = cursor.1;
        job.produced = produced;
        job.errors = errors;
        job.shards += 1;
        job.last_failure = None;
        job.complete = produced + errors == job.total;
        Ok(())
    }

    /// Stream a snapshot of committed synthetic and terminal error records.
    pub fn visit(
        &self,
        id: &str,
        mut visitor: impl FnMut(Record) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        let job = self.inspect(id)?;
        let mut ordinal = 0;
        for sequence in 0..job.shards {
            let shard = self
                .shard(id, sequence)?
                .ok_or(Error::Invalid("missing synthetic shard"))?;
            if shard.first_ordinal != ordinal {
                return Err(Error::Invalid("synthetic manifest order mismatch"));
            }
            let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(shard.path)?)?;
            let metadata = reader.schema().metadata();
            if metadata.get("bde.generation_id") != Some(&job.id)
                || metadata
                    .get("bde.synthetic_schema")
                    .and_then(|value| value.parse::<u32>().ok())
                    != Some(job.schema)
            {
                return Err(Error::Invalid("synthetic shard provenance mismatch"));
            }
            for batch in reader.with_batch_size(MAX_BATCH).build()? {
                let batch = batch?;
                for value in decode(&batch)? {
                    if ordinal != value.ordinal
                        || !value.synthetic
                        || value.id != format!("{id}:{ordinal}")
                    {
                        return Err(Error::Invalid("synthetic record identity mismatch"));
                    }
                    ordinal += 1;
                    if visitor(value)?.is_break() {
                        return Ok(());
                    }
                }
            }
            if ordinal != shard.first_ordinal + shard.rows {
                return Err(Error::Invalid("synthetic shard row count mismatch"));
            }
        }
        if ordinal != job.produced + job.errors {
            return Err(Error::Invalid("synthetic manifest total mismatch"));
        }
        Ok(())
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn record(
    policy: &Policy,
    request: Request,
    reply: Reply,
    ordinal: u64,
    generator: &mut impl Generator,
) -> Result<Record, Error> {
    let (outcome, usage) = match reply.outcome {
        ReplyOutcome::Output { json, usage } => match policy.parse_output(&json) {
            Ok(value) => (Outcome::Output(value), usage),
            Err(code) => {
                generator.malformed_output(&request.id, code, &json);
                (Outcome::Error(code.into()), usage)
            }
        },
        ReplyOutcome::Error(code) => (
            Outcome::Error(if super::key(&code) {
                code
            } else {
                "invalid_error_code".into()
            }),
            None,
        ),
    };
    let content_sha256 = match &outcome {
        Outcome::Output(payload) => Some(digest(&serde_json::to_vec(payload)?)),
        Outcome::Error(_) => None,
    };
    Ok(Record {
        id: request.id,
        ordinal,
        synthetic: true,
        origin: request.origin,
        prompt_sha256: digest(request.prompt.as_bytes()),
        content_sha256,
        usage,
        outcome,
    })
}

fn version(db: &Connection) -> rusqlite::Result<i64> {
    db.pragma_query_value(None, "user_version", |row| row.get(0))
}

fn array<'a, A: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a A, Error> {
    batch
        .column_by_name(name)
        .and_then(|value| value.as_any().downcast_ref::<A>())
        .filter(|value| value.null_count() == 0)
        .ok_or(Error::Invalid("invalid Parquet input column"))
}

fn strings<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray, Error> {
    array(batch, name)
}

fn encode(job: &Job, records: &[Record]) -> Result<RecordBatch, Error> {
    let mut ids = StringBuilder::new();
    let mut origin = StringBuilder::new();
    let mut prompt = StringBuilder::new();
    let mut content = StringBuilder::new();
    let mut usage = StringBuilder::new();
    let mut outcome = StringBuilder::new();
    for record in records {
        ids.append_value(&record.id);
        origin.append_value(serde_json::to_string(&record.origin)?);
        prompt.append_value(&record.prompt_sha256);
        content.append_option(record.content_sha256.as_deref());
        usage.append_value(serde_json::to_string(&record.usage)?);
        outcome.append_value(serde_json::to_string(&record.outcome)?);
    }
    let schema = Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt64, false),
            Field::new("synthetic", DataType::Boolean, false),
            Field::new("origin_json", DataType::Utf8, false),
            Field::new("prompt_sha256", DataType::Utf8, false),
            Field::new("content_sha256", DataType::Utf8, true),
            Field::new("usage_json", DataType::Utf8, false),
            Field::new("outcome_json", DataType::Utf8, false),
        ],
        HashMap::from([
            ("bde.generation_id".into(), job.id.clone()),
            ("bde.synthetic_schema".into(), job.schema.to_string()),
        ]),
    );
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(ids.finish()),
            Arc::new(UInt64Array::from_iter_values(
                records.iter().map(|r| r.ordinal),
            )),
            Arc::new(BooleanArray::from_iter(
                records.iter().map(|r| Some(r.synthetic)),
            )),
            Arc::new(origin.finish()),
            Arc::new(prompt.finish()),
            Arc::new(content.finish()),
            Arc::new(usage.finish()),
            Arc::new(outcome.finish()),
        ],
    )?)
}

pub(crate) fn decode(batch: &RecordBatch) -> Result<Vec<Record>, Error> {
    let ids = strings(batch, "id")?;
    let ordinals: &UInt64Array = array(batch, "ordinal")?;
    let synthetic: &BooleanArray = array(batch, "synthetic")?;
    let origins = strings(batch, "origin_json")?;
    let prompts = strings(batch, "prompt_sha256")?;
    let contents = batch
        .column_by_name("content_sha256")
        .and_then(|v| v.as_any().downcast_ref::<StringArray>())
        .ok_or(Error::Invalid("missing content digest column"))?;
    let usage = strings(batch, "usage_json")?;
    let outcome = strings(batch, "outcome_json")?;
    (0..batch.num_rows())
        .map(|row| {
            Ok(Record {
                id: ids.value(row).into(),
                ordinal: ordinals.value(row),
                synthetic: synthetic.value(row),
                origin: serde_json::from_str(origins.value(row))?,
                prompt_sha256: prompts.value(row).into(),
                content_sha256: (!contents.is_null(row)).then(|| contents.value(row).to_owned()),
                usage: serde_json::from_str(usage.value(row))?,
                outcome: serde_json::from_str(outcome.value(row))?,
            })
        })
        .collect()
}
