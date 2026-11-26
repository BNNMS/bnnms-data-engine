use super::{
    Chunk, Error, Evaluator, EvaluatorIdentity, MAX_BATCH, Outcome, Policy, SCORING_SCHEMA_VERSION,
    Selection, normalize,
};
use crate::{dataset, processing::Processor};
use arrow_array::{Array, StringArray};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    ops::ControlFlow,
    path::{Path, PathBuf},
    time::Duration,
};

const SQL: &str = "
CREATE TABLE jobs (
    id TEXT PRIMARY KEY NOT NULL, processing_id TEXT NOT NULL, spec TEXT NOT NULL,
    schema INTEGER NOT NULL, input_shards INTEGER NOT NULL,
    next_shard INTEGER NOT NULL DEFAULT 0, next_row INTEGER NOT NULL DEFAULT 0,
    scored INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0, last_failure TEXT
);
CREATE TABLE records (
    job TEXT NOT NULL REFERENCES jobs(id), ordinal INTEGER NOT NULL, chunk TEXT NOT NULL,
    outcome TEXT NOT NULL, PRIMARY KEY(job,ordinal), UNIQUE(job,chunk)
) WITHOUT ROWID;
PRAGMA user_version=1;
";

#[derive(Debug, Serialize, Deserialize)]
pub struct Spec {
    pub evaluator: EvaluatorIdentity,
    pub policy: Policy,
    pub batch_size: usize,
}

#[derive(Debug, Serialize)]
pub struct Job {
    pub id: String,
    pub processing_id: String,
    pub spec: Spec,
    pub schema: u32,
    pub input_shards: u64,
    pub next_shard: u64,
    pub next_row: usize,
    pub scored: u64,
    pub errors: u64,
    pub last_failure: Option<String>,
    pub complete: bool,
}

#[derive(Debug, Serialize)]
pub struct Record {
    pub ordinal: u64,
    pub chunk_id: String,
    pub outcome: Outcome,
}

pub struct EvaluationStore {
    root: PathBuf,
    db: Connection,
}

impl EvaluationStore {
    pub fn open(data_dir: &Path) -> Result<Self, Error> {
        let data_dir = data_dir.canonicalize()?;
        dataset::require_private_dir(&data_dir)?;
        let root = data_dir.join("evaluation");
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
        let root = data_dir.canonicalize()?.join("evaluation");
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
            "SELECT processing_id,spec,schema,input_shards,next_shard,next_row,scored,errors,last_failure FROM jobs WHERE id=?1",
            [id], |row| {
                let input_shards = row.get(3)?;
                let next_shard = row.get(4)?;
                Ok(Job {
                    id: id.into(), processing_id: row.get(0)?, spec: decode(row.get(1)?, 1)?,
                    schema: row.get(2)?, input_shards, next_shard, next_row: row.get(5)?,
                    scored: row.get(6)?, errors: row.get(7)?, last_failure: row.get(8)?, complete: input_shards == next_shard,
                })
            },
        ).optional()?.ok_or(Error::Unknown)?;
        if job.schema != SCORING_SCHEMA_VERSION {
            return Err(Error::Schema(job.schema.into()));
        }
        Ok(job)
    }

    /// Stage or resume the evaluation. The callback can pause after a durable batch.
    pub fn run(
        &mut self,
        processor: &Processor,
        processing_id: &str,
        policy: &Policy,
        batch_size: usize,
        evaluator: &mut impl Evaluator,
        mut progress: impl FnMut(&Job) -> ControlFlow<()>,
    ) -> Result<Job, Error> {
        policy.validate()?;
        evaluator.identity().validate()?;
        if !(1..=MAX_BATCH).contains(&batch_size) {
            return Err(Error::Invalid("batch size must be 1 to 32"));
        }
        let input = processor.inspect(processing_id)?;
        if !input.complete {
            return Err(Error::Invalid("processing job must be complete"));
        }
        let spec = Spec {
            evaluator: evaluator.identity().clone(),
            policy: policy.clone(),
            batch_size,
        };
        let identity = serde_json::to_vec(&(
            SCORING_SCHEMA_VERSION,
            input.chunk_schema,
            processing_id,
            &spec,
        ))?;
        let id = format!("{:x}", Sha256::digest(identity));
        let lock = dataset::private_file_options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join(format!("{id}.lock")))?;
        match lock.try_lock() {
            Ok(()) => (),
            Err(std::fs::TryLockError::WouldBlock) => return Err(Error::Busy),
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        self.db.execute("INSERT OR IGNORE INTO jobs(id,processing_id,spec,schema,input_shards) VALUES (?1,?2,?3,?4,?5)",
            params![id,processing_id,serde_json::to_string(&spec)?,SCORING_SCHEMA_VERSION,input.next_shard])?;
        let mut job = self.inspect(&id)?;
        if progress(&job).is_break() {
            return Ok(job);
        }
        while !job.complete {
            let sequence = job.next_shard;
            let path = processor
                .shard(processing_id, sequence)?
                .ok_or(Error::Invalid("missing committed chunk shard"))?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
            let metadata = reader.schema().metadata();
            if metadata.get("bde.processing_id") != Some(&job.processing_id)
                || metadata
                    .get("bde.chunk_schema")
                    .and_then(|value| value.parse::<u32>().ok())
                    != Some(input.chunk_schema)
            {
                return Err(Error::Invalid("chunk shard provenance or schema mismatch"));
            }
            let total = usize::try_from(reader.metadata().file_metadata().num_rows())
                .map_err(|_| Error::Invalid("invalid chunk shard row count"))?;
            if job.next_row > total {
                return Err(Error::Invalid("checkpoint exceeds chunk shard"));
            }
            let projection = ProjectionMask::columns(reader.parquet_schema(), ["chunk_id", "text"]);
            let batch_reader = reader
                .with_projection(projection)
                .with_offset(job.next_row)
                .with_batch_size(batch_size)
                .build()?;
            for batch in batch_reader {
                let batch = batch?;
                let strings = |name| {
                    batch
                        .column_by_name(name)
                        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
                        .filter(|column| column.null_count() == 0)
                        .ok_or(Error::Invalid("invalid chunk input columns"))
                };
                let ids = strings("chunk_id")?;
                let texts = strings("text")?;
                let chunks: Vec<_> = (0..batch.num_rows())
                    .map(|row| Chunk {
                        id: ids.value(row),
                        text: texts.value(row),
                    })
                    .collect();
                let results = match evaluator.evaluate(policy, &chunks) {
                    Ok(results) => results,
                    Err(error) => {
                        let code = match &error {
                            Error::Inference(crate::inference::Error::Worker(
                                crate::worker::Error::Rejected { code },
                            )) => code.as_str(),
                            Error::Json(_) => "malformed_reply",
                            _ => "evaluator_failure",
                        };
                        self.note_failure(&id, code)?;
                        return Err(error);
                    }
                };
                if results.len() != chunks.len()
                    || results
                        .iter()
                        .zip(&chunks)
                        .any(|(result, chunk)| result.chunk_id != chunk.id)
                {
                    self.note_failure(&id, "misaligned_reply")?;
                    return Err(Error::Misaligned);
                }
                let next_row = job.next_row + chunks.len();
                if next_row > total {
                    return Err(Error::Invalid("chunk shard row count mismatch"));
                }
                let mut scored = job.scored;
                let mut errors = job.errors;
                let tx = self.db.transaction()?;
                let mut insert = tx.prepare_cached(
                    "INSERT INTO records(job,ordinal,chunk,outcome) VALUES (?1,?2,?3,?4)",
                )?;
                for result in results {
                    let outcome = normalize(policy, result.outcome);
                    insert.execute(params![
                        id,
                        scored + errors,
                        result.chunk_id,
                        serde_json::to_string(&outcome)?
                    ])?;
                    match outcome {
                        Outcome::Scores(_) => scored += 1,
                        Outcome::Error(_) => errors += 1,
                    }
                }
                drop(insert);
                let (shard, row) = if next_row == total {
                    (job.next_shard + 1, 0)
                } else {
                    (job.next_shard, next_row)
                };
                tx.execute(
                    "UPDATE jobs SET next_shard=?2,next_row=?3,scored=?4,errors=?5,last_failure=NULL WHERE id=?1",
                    params![id, shard, row, scored, errors],
                )?;
                tx.commit()?;
                job.next_shard = shard;
                job.next_row = row;
                job.scored = scored;
                job.errors = errors;
                job.last_failure = None;
                job.complete = job.next_shard == job.input_shards;
                if progress(&job).is_break() {
                    return Ok(job);
                }
            }
            if total == 0 {
                self.db
                    .execute("UPDATE jobs SET next_shard=next_shard+1 WHERE id=?1", [&id])?;
                job.next_shard += 1;
                job.complete = job.next_shard == job.input_shards;
                if progress(&job).is_break() {
                    return Ok(job);
                }
            } else if job.next_shard == sequence {
                return Err(Error::Invalid("chunk shard row count mismatch"));
            }
        }
        Ok(job)
    }

    fn note_failure(&self, id: &str, code: &str) -> Result<(), Error> {
        let code = if super::key(code) {
            code
        } else {
            "evaluator_failure"
        };
        self.db.execute(
            "UPDATE jobs SET last_failure=?2 WHERE id=?1",
            params![id, code],
        )?;
        Ok(())
    }

    /// Find the stored result for a chunk without running the evaluator.
    pub fn record(&self, id: &str, chunk: &str) -> Result<Option<Record>, Error> {
        let mut statement = self.db.prepare_cached(
            "SELECT ordinal,chunk,outcome FROM records WHERE job=?1 AND chunk=?2",
        )?;
        Ok(statement
            .query_row(params![id, chunk], |row| {
                Ok(Record {
                    ordinal: row.get(0)?,
                    chunk_id: row.get(1)?,
                    outcome: decode(row.get(2)?, 2)?,
                })
            })
            .optional()?)
    }

    /// Stream durable rows in corpus order. Selection is inclusive and excludes errors.
    /// Pass no selection to inspect both score and error records.
    pub fn visit(
        &self,
        id: &str,
        selection: Option<&Selection>,
        mut visitor: impl FnMut(Record) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        let job = self.inspect(id)?;
        if let Some(selection) = selection {
            if !job.complete {
                return Err(Error::Invalid("selection requires a completed evaluation"));
            }
            selection.validate(&job.spec.policy)?;
        }
        let mut statement = self
            .db
            .prepare("SELECT ordinal,chunk,outcome FROM records WHERE job=?1 ORDER BY ordinal")?;
        let mut rows = statement.query([id])?;
        while let Some(row) = rows.next()? {
            let record = Record {
                ordinal: row.get(0)?,
                chunk_id: row.get(1)?,
                outcome: decode(row.get(2)?, 2)?,
            };
            let included = match (selection, &record.outcome) {
                (None, _) => true,
                (Some(selection), Outcome::Scores(scores)) => scores.iter().all(|score| {
                    selection
                        .minimums
                        .get(&score.criterion)
                        .is_none_or(|minimum| score.value >= *minimum)
                }),
                (Some(_), Outcome::Error(_)) => false,
            };
            if included && visitor(record)?.is_break() {
                break;
            }
        }
        Ok(())
    }
}

fn version(db: &Connection) -> rusqlite::Result<i64> {
    db.pragma_query_value(None, "user_version", |row| row.get(0))
}

fn decode<T: serde::de::DeserializeOwned>(value: String, col: usize) -> rusqlite::Result<T> {
    serde_json::from_str(&value).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Text, Box::new(error))
    })
}
