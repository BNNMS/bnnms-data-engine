//! Offline verification and reference-only immutable corpus versions.
mod compose;
mod input;
mod verify;
pub use compose::{
    Composition, CorpusPlan, CorpusSource, Manifest, Reference, ShardReference, SourceProvenance,
    Statistics,
};
pub use input::{Descriptor, ImportProvenance};
pub use verify::{
    Check, Decision, Finding, Method, ResultRow as VerificationResult, Status, Validation,
    Validator, ValidatorSpec, Verification, VerificationSpec,
};

use crate::dataset;
use rusqlite::{Connection, OpenFlags, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Input(#[from] crate::dataset::Error),
    #[error(transparent)]
    Processing(#[from] crate::processing::Error),
    #[error(transparent)]
    Generation(#[from] crate::generation::Error),
    #[error(transparent)]
    Evaluation(#[from] crate::evaluation::Error),
    #[error(transparent)]
    Sql(#[from] rusqlite::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error(transparent)]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("invalid corpus TOML")]
    Toml,
    #[error("invalid corpus operation: {0}")]
    Invalid(&'static str),
    #[error("corpus integrity error: {0}")]
    Integrity(&'static str),
    #[error("unknown corpus or verification identity")]
    Unknown,
    #[error("unsupported corpus catalog version {0}")]
    Schema(i64),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Chunks { id: String },
    Synthetic { id: String },
}

impl Source {
    pub fn id(&self) -> &str {
        match self {
            Self::Chunks { id } | Self::Synthetic { id } => id,
        }
    }
}

/// An input supplied to a validator. Hashes identify bytes, independently of validator conclusions.
#[derive(Debug)]
pub struct Candidate {
    pub id: String,
    pub declared_sha256: Option<String>,
    pub content: Content,
    pub tokens: Option<u64>,
    pub document_id: Option<String>,
    pub origin: Option<crate::generation::Origin>,
}

#[derive(Debug)]
pub enum Content {
    Text(String),
    Structured(serde_json::Value),
    GenerationError,
}

const SCHEMA: &str = "
CREATE TABLE verification (
    id TEXT PRIMARY KEY, spec TEXT NOT NULL, shards INTEGER NOT NULL, next_shard INTEGER NOT NULL DEFAULT 0, rows INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE findings (
    job TEXT NOT NULL REFERENCES verification(id), sequence INTEGER NOT NULL, row INTEGER NOT NULL,
    record_id TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(job,sequence,row), UNIQUE(job,record_id)
) WITHOUT ROWID;
CREATE TABLE seen (
    job TEXT NOT NULL REFERENCES verification(id), digest TEXT NOT NULL,
    PRIMARY KEY(job,digest)
) WITHOUT ROWID;
CREATE TABLE builds (
    id TEXT PRIMARY KEY, plan TEXT NOT NULL, descriptors TEXT NOT NULL, stats TEXT NOT NULL,
    next_source INTEGER NOT NULL DEFAULT 0, next_shard INTEGER NOT NULL DEFAULT 0,
    version TEXT UNIQUE
);
CREATE TABLE refs (
    build TEXT NOT NULL REFERENCES builds(id), ordinal INTEGER NOT NULL,
    source INTEGER NOT NULL, shard INTEGER NOT NULL, row INTEGER NOT NULL,
    record_id TEXT NOT NULL, digest TEXT NOT NULL, status TEXT NOT NULL,
    PRIMARY KEY(build,ordinal), UNIQUE(build,record_id)
) WITHOUT ROWID;
CREATE TABLE files (
    build TEXT NOT NULL REFERENCES builds(id), source INTEGER NOT NULL, shard INTEGER NOT NULL,
    digest TEXT NOT NULL, PRIMARY KEY(build,source,shard)
) WITHOUT ROWID;
CREATE TRIGGER immutable_builds_update BEFORE UPDATE ON builds
WHEN OLD.version IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_builds_delete BEFORE DELETE ON builds
WHEN OLD.version IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_files_insert BEFORE INSERT ON files
WHEN EXISTS(SELECT 1 FROM builds WHERE id=NEW.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_files_update BEFORE UPDATE ON files
WHEN EXISTS(SELECT 1 FROM builds WHERE id=OLD.build AND version IS NOT NULL) OR EXISTS(SELECT 1 FROM builds WHERE id=NEW.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_files_delete BEFORE DELETE ON files
WHEN EXISTS(SELECT 1 FROM builds WHERE id=OLD.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_refs_insert BEFORE INSERT ON refs
WHEN EXISTS(SELECT 1 FROM builds WHERE id=NEW.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_refs_update BEFORE UPDATE ON refs
WHEN EXISTS(SELECT 1 FROM builds WHERE id=OLD.build AND version IS NOT NULL) OR EXISTS(SELECT 1 FROM builds WHERE id=NEW.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
CREATE TRIGGER immutable_refs_delete BEFORE DELETE ON refs
WHEN EXISTS(SELECT 1 FROM builds WHERE id=OLD.build AND version IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'finalized manifest is immutable'); END;
PRAGMA user_version=1;
";

pub struct Catalog {
    root: PathBuf,
    db: Connection,
}

impl Catalog {
    pub fn open(root: &Path) -> Result<Self, Error> {
        Self::connect(root, true)
    }

    pub fn open_read_only(root: &Path) -> Result<Self, Error> {
        Self::connect(root, false)
    }

    fn connect(root: &Path, writable: bool) -> Result<Self, Error> {
        let root = if writable {
            dataset::durable_dir(root)?
        } else {
            root.canonicalize()?
        };
        let dir = root.join("corpus");
        if writable {
            dataset::private_dir_builder()
                .recursive(true)
                .create(&dir)?;
            dataset::sync_dir(&root)?;
        }
        let mut db = if writable {
            dataset::open_catalog(&dir.join("catalog.sqlite3"))?
        } else {
            Connection::open_with_flags(
                dir.join("catalog.sqlite3"),
                OpenFlags::SQLITE_OPEN_READ_ONLY,
            )?
        };
        db.busy_timeout(std::time::Duration::from_secs(30))?;
        db.pragma_update(None, "foreign_keys", true)?;
        db.pragma_update(None, "cache_size", -2048)?;
        db.pragma_update(None, "temp_store", "FILE")?;
        if writable {
            db.pragma_update(None, "synchronous", "EXTRA")?;
            let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
            match version(&tx)? {
                0 => tx.execute_batch(SCHEMA)?,
                1 => (),
                value => return Err(Error::Schema(value)),
            }
            tx.commit()?;
            dataset::sync_dir(&dir)?;
        } else if version(&db)? != 1 {
            return Err(Error::Schema(version(&db)?));
        }
        Ok(Self { root, db })
    }
}

fn version(db: &Connection) -> rusqlite::Result<i64> {
    db.pragma_query_value(None, "user_version", |row| row.get(0))
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_toml<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Error> {
    let mut raw = String::new();
    File::open(path)?.take(1_048_577).read_to_string(&mut raw)?;
    if raw.len() > 1_048_576 {
        return Err(Error::Toml);
    }
    toml::from_str(&raw).map_err(|_| Error::Toml)
}

fn code(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}
