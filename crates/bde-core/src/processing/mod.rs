//! Deterministic, resumable derivation of training chunks from a completed import.
mod byte_bpe;
mod text;
pub use byte_bpe::ByteBpe;

use crate::dataset::{self, Store};
use arrow_array::{Array, RecordBatch, StringArray, UInt64Array, builder::StringBuilder};
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::{Compression, ZstdLevel},
    file::properties::WriterProperties,
};
use rayon::prelude::*;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read},
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

pub const CHUNK_SCHEMA_VERSION: u32 = 1;
const SQL: &str = "
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, import_id TEXT NOT NULL, tokenizer TEXT NOT NULL,
    policy TEXT NOT NULL, input_shards INTEGER NOT NULL,
    next_shard INTEGER NOT NULL DEFAULT 0, documents INTEGER NOT NULL DEFAULT 0,
    chunks INTEGER NOT NULL DEFAULT 0, filtered INTEGER NOT NULL DEFAULT 0,
    exact INTEGER NOT NULL DEFAULT 0, near INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE seen (
    job TEXT NOT NULL, digest BLOB NOT NULL, signature INTEGER,
    b0 INTEGER, b1 INTEGER, b2 INTEGER, b3 INTEGER,
    PRIMARY KEY (job,digest)
) WITHOUT ROWID;
CREATE INDEX band0 ON seen(job,b0) WHERE b0 IS NOT NULL;
CREATE INDEX band1 ON seen(job,b1) WHERE b1 IS NOT NULL;
CREATE INDEX band2 ON seen(job,b2) WHERE b2 IS NOT NULL;
CREATE INDEX band3 ON seen(job,b3) WHERE b3 IS NOT NULL;
PRAGMA user_version=1;
";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Dataset(#[from] dataset::Error),
    #[error("processing I/O: {0}")]
    Io(#[from] io::Error),
    #[error("processing catalog: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("processing Parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("processing Arrow batch: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("processing policy encoding failed")]
    Json(#[from] serde_json::Error),
    #[error("invalid processing options: {0}")]
    Invalid(&'static str),
    #[error("invalid processing TOML policy")]
    Policy,
    #[error("failed to load or run local tokenizer")]
    Tokenizer,
    #[error("failed to create processing thread pool")]
    Threads,
    #[error("unknown processing job")]
    Unknown,
    #[error("unsupported processing catalog version: {0}")]
    Schema(i64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    pub target_tokens: usize,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub min_letter_percent: usize,
    pub trim_lines: bool,
    pub strip_controls: bool,
    pub exact_dedup: bool,
    /// Zero disables SimHash. Distances 1 through 3 use exact band candidate retrieval.
    pub near_distance: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            target_tokens: 768,
            max_tokens: 1024,
            min_tokens: 1,
            min_letter_percent: 0,
            trim_lines: true,
            strip_controls: true,
            exact_dedup: true,
            near_distance: 3,
        }
    }
}

impl Policy {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut raw = String::new();
        File::open(path)?.take(65537).read_to_string(&mut raw)?;
        if raw.len() > 65536 {
            return Err(Error::Policy);
        }
        let policy: Self = toml::from_str(&raw).map_err(|_| Error::Policy)?;
        policy.validate()?;
        Ok(policy)
    }

    fn validate(&self) -> Result<(), Error> {
        if !(16..=8192).contains(&self.max_tokens)
            || !(16..=self.max_tokens).contains(&self.target_tokens)
            || self.min_tokens > self.max_tokens
            || self.min_letter_percent > 100
            || self.near_distance > 3
        {
            return Err(Error::Invalid(
                "invalid token limits, letter percentage or near distance",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Job {
    pub id: String,
    pub import_id: String,
    pub tokenizer: String,
    pub policy: Policy,
    pub chunk_schema: u32,
    pub input_shards: u64,
    pub next_shard: u64,
    pub documents: u64,
    pub chunks: u64,
    pub filtered: u64,
    pub exact_duplicates: u64,
    pub near_duplicates: u64,
    pub complete: bool,
}

pub struct Processor {
    root: PathBuf,
    db: Connection,
}

impl Processor {
    pub fn open(data_dir: &Path) -> Result<Self, Error> {
        let data_dir = data_dir.canonicalize()?;
        dataset::require_private_dir(&data_dir)?;
        let root = data_dir.join("processing");
        dataset::private_dir_builder()
            .recursive(true)
            .create(&root)?;
        dataset::sync_dir(&data_dir)?;
        let mut db = dataset::open_catalog(&root.join("catalog.sqlite3"))?;
        db.busy_timeout(Duration::from_secs(30))?;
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
        let root = data_dir.canonicalize()?.join("processing");
        let db = Connection::open_with_flags(
            root.join("catalog.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        db.busy_timeout(Duration::from_secs(30))?;
        let version = version(&db)?;
        if version != 1 {
            return Err(Error::Schema(version));
        }
        Ok(Self { root, db })
    }

    pub fn inspect(&self, id: &str) -> Result<Job, Error> {
        dataset::validate_id(id)?;
        lookup(&self.db, id)
    }

    /// Return a committed chunk shard. Completed sequences with zero accepted rows
    /// still contain a valid empty Parquet file.
    pub fn shard(&self, id: &str, sequence: u64) -> Result<Option<PathBuf>, Error> {
        let job = self.inspect(id)?;
        if sequence >= job.next_shard {
            return Ok(None);
        }
        let path = output_path(&self.root.join(id), sequence);
        fs::metadata(&path)?;
        Ok(Some(path))
    }

    /// Start or resume the job for an import and policy. Thread count does not
    /// affect job identity. The callback runs at staging and after each commit.
    pub fn run(
        &mut self,
        source: &Store,
        import_id: &str,
        policy: &Policy,
        tokenizer_path: Option<&Path>,
        threads: usize,
        mut progress: impl FnMut(&Job) -> ControlFlow<()>,
    ) -> Result<Job, Error> {
        policy.validate()?;
        if threads == 0 {
            return Err(Error::Invalid("cpu threads must be positive"));
        }
        let import = source.inspect(import_id)?;
        if !import.complete {
            return Err(Error::Invalid("input import must be complete"));
        }
        let (tokenizer, fingerprint) = text::Tokenizer::load(tokenizer_path)?;
        let encoded = serde_json::to_string(policy)?;
        let identity =
            serde_json::to_vec(&(CHUNK_SCHEMA_VERSION, import_id, &fingerprint, policy))?;
        let id = format!("{:x}", Sha256::digest(identity));
        let dir = self.root.join(&id);
        dataset::private_dir_builder()
            .recursive(true)
            .create(&dir)?;
        dataset::sync_dir(&self.root)?;
        self.db.execute(
            "INSERT OR IGNORE INTO jobs(id,import_id,tokenizer,policy,input_shards)
             VALUES (?1,?2,?3,?4,?5)",
            params![id, import_id, fingerprint, encoded, import.shards],
        )?;
        let mut job = self.inspect(&id)?;
        if progress(&job).is_break() || job.complete {
            return Ok(job);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.min(16))
            .build()
            .map_err(|_| Error::Threads)?;
        while !job.complete {
            job = self.advance(source, &id, &tokenizer, &pool)?;
            if progress(&job).is_break() {
                break;
            }
        }
        Ok(job)
    }

    fn advance(
        &mut self,
        source: &Store,
        id: &str,
        tokenizer: &text::Tokenizer,
        pool: &rayon::ThreadPool,
    ) -> Result<Job, Error> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut job = lookup(&tx, id)?;
        if job.complete {
            return Ok(job);
        }
        let shard = source
            .shard(&job.import_id, job.next_shard)?
            .ok_or(Error::Invalid("missing input shard"))?;
        let input = ParquetRecordBatchReaderBuilder::try_new(File::open(shard.path)?)?;
        let dir = self.root.join(id);
        let staged = dir.join("pending.parquet");
        let schema = output_schema(&job);
        let properties = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .build();
        let mut writer = ArrowWriter::try_new(
            dataset::create_pending_shard(&staged)?,
            schema.clone(),
            Some(properties),
        )?;
        let mut count = 0;
        let mut dedup = Dedup::new(&tx)?;
        // BDE-002 limits each document to a 1 MiB input record.
        for batch in input.with_batch_size(16).build()? {
            let batch = batch?;
            let ids = strings(&batch, "document_id")?;
            let texts = strings(&batch, "text")?;
            let prepared: Vec<Result<text::Document, Error>> = pool.install(|| {
                (0..batch.num_rows())
                    .into_par_iter()
                    .map(|row| text::prepare(texts.value(row), &job.policy, tokenizer))
                    .collect()
            });
            for (row, result) in prepared.into_iter().enumerate() {
                let document = result?;
                job.filtered += document.filtered;
                let accepted = dedup.accept(&mut job, &document)?;
                if !accepted.is_empty() {
                    writer.write(&chunk_batch(
                        schema.clone(),
                        ids.value(row),
                        &document,
                        &accepted,
                    )?)?;
                    if writer.in_progress_size() >= 4 * 1024 * 1024 {
                        writer.flush()?;
                    }
                }
                count += 1;
            }
        }
        drop(dedup);
        if count != shard.row_count {
            return Err(Error::Invalid("input shard row count mismatch"));
        }
        writer.into_inner()?.sync_all()?;
        fs::rename(staged, output_path(&dir, job.next_shard))?;
        dataset::sync_dir(&dir)?;
        job.next_shard += 1;
        job.documents += count;
        job.complete = job.next_shard == job.input_shards;
        tx.execute(
            "UPDATE jobs SET next_shard=?2,documents=?3,chunks=?4,filtered=?5,exact=?6,near=?7
                    WHERE id=?1",
            params![
                id,
                job.next_shard,
                job.documents,
                job.chunks,
                job.filtered,
                job.exact_duplicates,
                job.near_duplicates
            ],
        )?;
        tx.commit()?;
        Ok(job)
    }
}

fn version(db: &Connection) -> rusqlite::Result<i64> {
    db.pragma_query_value(None, "user_version", |row| row.get(0))
}

fn lookup(db: &Connection, id: &str) -> Result<Job, Error> {
    let result = db.query_row(
        "SELECT import_id,tokenizer,policy,input_shards,next_shard,documents,chunks,filtered,exact,near
         FROM jobs WHERE id=?1", [id], |row| {
            let policy: String = row.get(2)?;
            let policy = serde_json::from_str(&policy).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(2, rusqlite::types::Type::Text, Box::new(error))
            })?;
            let input_shards = row.get(3)?;
            let next_shard = row.get(4)?;
            Ok(Job { id: id.into(), import_id: row.get(0)?, tokenizer: row.get(1)?, policy,
                chunk_schema: CHUNK_SCHEMA_VERSION, input_shards, next_shard, documents: row.get(5)?,
                chunks: row.get(6)?, filtered: row.get(7)?, exact_duplicates: row.get(8)?,
                near_duplicates: row.get(9)?, complete: input_shards == next_shard })
        }).optional()?;
    result.ok_or(Error::Unknown)
}

fn output_path(dir: &Path, sequence: u64) -> PathBuf {
    dir.join(format!("{sequence:020}.parquet"))
}

fn strings<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray, Error> {
    let array = batch
        .column_by_name(name)
        .and_then(|value| value.as_any().downcast_ref::<StringArray>())
        .ok_or(Error::Invalid("input shard document schema mismatch"))?;
    if array.null_count() != 0 {
        return Err(Error::Invalid("input shard has null required fields"));
    }
    Ok(array)
}

fn output_schema(job: &Job) -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("chunk_id", DataType::Utf8, false),
            Field::new("document_id", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("content_sha256", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt64, false),
            Field::new("normalized_start", DataType::UInt64, false),
            Field::new("normalized_end", DataType::UInt64, false),
            Field::new("token_count", DataType::UInt64, false),
        ],
        HashMap::from([
            ("bde.chunk_schema".into(), CHUNK_SCHEMA_VERSION.to_string()),
            ("bde.processing_id".into(), job.id.clone()),
            ("bde.import_id".into(), job.import_id.clone()),
            ("bde.tokenizer".into(), job.tokenizer.clone()),
            (
                "bde.tokenizer_format".into(),
                job.tokenizer
                    .split_once(":sha256:")
                    .map_or_else(
                        || {
                            if job.tokenizer.starts_with("sha256:") {
                                "huggingface-json"
                            } else {
                                "unicode-word-boundaries-v1"
                            }
                        },
                        |(format, _)| format,
                    )
                    .into(),
            ),
        ]),
    ))
}

fn chunk_batch(
    schema: Arc<Schema>,
    document_id: &str,
    document: &text::Document,
    accepted: &[&text::Chunk],
) -> Result<RecordBatch, Error> {
    let mut ids = StringBuilder::new();
    let mut source = StringBuilder::new();
    let mut text = StringBuilder::new();
    let mut hash = StringBuilder::new();
    let job_id = &schema.metadata()["bde.processing_id"];
    for chunk in accepted {
        ids.append_value(format!("{job_id}:{document_id}:{}", chunk.ordinal));
        source.append_value(document_id);
        text.append_value(&document.text[chunk.start..chunk.end]);
        hash.append_value(
            chunk
                .digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        );
    }
    let integer = |field: fn(&text::Chunk) -> usize| {
        Arc::new(UInt64Array::from_iter_values(
            accepted.iter().map(|&chunk| field(chunk) as u64),
        ))
    };
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids.finish()),
            Arc::new(source.finish()),
            Arc::new(text.finish()),
            Arc::new(hash.finish()),
            integer(|chunk| chunk.ordinal),
            integer(|chunk| chunk.start),
            integer(|chunk| chunk.end),
            integer(|chunk| chunk.tokens),
        ],
    )?)
}

struct Dedup<'a> {
    exact: rusqlite::CachedStatement<'a>,
    insert: rusqlite::CachedStatement<'a>,
    bands: Vec<rusqlite::CachedStatement<'a>>,
}

impl<'a> Dedup<'a> {
    fn new(db: &'a Connection) -> Result<Self, Error> {
        // Without statistics SQLite can choose the primary-key job prefix.
        // Force the band index so unrelated signatures are never scanned.
        let mut bands = Vec::new();
        for number in 0..4 {
            bands.push(db.prepare_cached(&format!(
                "SELECT signature,digest FROM seen INDEXED BY band{number} WHERE job=?1 AND b{number}=?2"
            ))?);
        }
        Ok(Self {
            exact: db.prepare_cached("SELECT 1 FROM seen WHERE job=?1 AND digest=?2")?,
            insert: db.prepare_cached(
                "INSERT OR IGNORE INTO seen(job,digest,signature,b0,b1,b2,b3) VALUES (?1,?2,?3,?4,?5,?6,?7)")?,
            bands,
        })
    }

    fn accept<'b>(
        &mut self,
        job: &mut Job,
        doc: &'b text::Document,
    ) -> Result<Vec<&'b text::Chunk>, Error> {
        let mut accepted = Vec::new();
        for chunk in &doc.chunks {
            let digest = chunk.digest.as_slice();
            if job.policy.exact_dedup && self.exact.exists(params![job.id, digest])? {
                job.exact_duplicates += 1;
                continue;
            }
            if let Some(signature) = chunk.simhash
                && self.is_near(job, signature, digest)?
            {
                job.near_duplicates += 1;
                continue;
            }
            if job.policy.exact_dedup || chunk.simhash.is_some() {
                let signature = chunk.simhash;
                self.insert.execute(params![
                    job.id,
                    digest,
                    signature.map(|value| value as i64),
                    signature.map(|value| band(value, 0)),
                    signature.map(|value| band(value, 1)),
                    signature.map(|value| band(value, 2)),
                    signature.map(|value| band(value, 3)),
                ])?;
            }
            accepted.push(chunk);
            job.chunks += 1;
        }
        Ok(accepted)
    }

    fn is_near(&mut self, job: &Job, signature: u64, digest: &[u8]) -> Result<bool, Error> {
        for (index, statement) in self.bands.iter_mut().enumerate() {
            let mut rows = statement.query(params![job.id, band(signature, index)])?;
            while let Some(row) = rows.next()? {
                let other: i64 = row.get(0)?;
                if (other as u64 ^ signature).count_ones() <= job.policy.near_distance {
                    // An exact match is independently configurable. When it is disabled,
                    // skip equal digests while still allowing other near neighbors.
                    if !job.policy.exact_dedup && row.get_ref(1)?.as_blob().ok() == Some(digest) {
                        continue;
                    }
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

fn band(signature: u64, index: usize) -> u16 {
    (signature >> (16 * index)) as u16
}
