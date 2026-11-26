//! Import immutable JSONL snapshots into catalogued Parquet document shards.
pub(crate) mod documents;
mod snapshot;

use snapshot::VerifiedSnapshot;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    time::Duration,
};

const CATALOG_VERSION: i64 = 1;
pub const DOCUMENT_SCHEMA_VERSION: i64 = 1;
pub const DEFAULT_MAX_REMOTE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const REMOTE_STAGING_BUDGET: u64 = DEFAULT_MAX_REMOTE_BYTES;
const REMOTE_PENDING: &str = ".remote-pending";
const SNAPSHOT: &str = "source.jsonl";
const CATALOG: &str = "
CREATE TABLE imports (
    id TEXT PRIMARY KEY NOT NULL,
    spec TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    source_bytes INTEGER NOT NULL,
    document_schema INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    rows INTEGER NOT NULL DEFAULT 0,
    shards INTEGER NOT NULL DEFAULT 0,
    complete INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
CREATE TABLE shards (
    import_id TEXT NOT NULL REFERENCES imports(id),
    sequence INTEGER NOT NULL,
    first_row INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    PRIMARY KEY (import_id, sequence)
);
PRAGMA user_version = 1;
";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("dataset storage I/O: {0}")]
    Io(#[from] io::Error),
    #[error("dataset catalog: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("dataset metadata encoding failed")]
    Json(#[from] serde_json::Error),
    #[error("Parquet storage: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow batch: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("invalid ingestion options: {0}")]
    Invalid(&'static str),
    #[error("unknown dataset import ID")]
    Unknown,
    #[error("unsupported catalog or document schema version: {0}")]
    Schema(i64),
    #[error("remote download failed")]
    Download,
    #[error("remote dataset exceeds the {limit}-byte download limit")]
    DownloadLimit { limit: u64 },
    #[error("another remote download is staging in this data directory")]
    RemoteBusy,
    #[error("remote staging would exceed the {REMOTE_STAGING_BUDGET}-byte store budget")]
    RemoteBudget,
    #[error("source SHA-256 does not match the requested checksum")]
    Checksum,
    #[error("invalid JSONL at record {row}, byte {offset}: {reason}")]
    Record {
        row: u64,
        offset: u64,
        reason: &'static str,
    },
    #[error("import snapshot is inconsistent with its catalog")]
    Snapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    Local { path: PathBuf },
    Remote { url: String, sha256: String },
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseStatus {
    #[default]
    Unknown,
    Declared,
    Incompatible,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportSpec {
    pub source: Source,
    pub dataset: String,
    pub revision: Option<String>,
    pub license: Option<String>,
    pub license_status: LicenseStatus,
}

#[derive(Debug, Serialize)]
pub struct Import {
    pub id: String,
    pub spec: ImportSpec,
    pub source_sha256: String,
    pub source_bytes: u64,
    pub document_schema: i64,
    pub byte_offset: u64,
    pub rows: u64,
    pub shards: u64,
    pub complete: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Shard {
    pub sequence: u64,
    pub first_row: u64,
    pub row_count: u64,
    pub path: PathBuf,
}

pub struct Store {
    root: PathBuf,
    db: Connection,
}

impl Store {
    /// Open or initialize a local dataset store. Each writer uses its own connection.
    pub fn open(root: &Path) -> Result<Self, Error> {
        let root = durable_dir(root)?;
        let db = open_catalog(&root.join("catalog.sqlite3"))?;
        Self::connect(root, db, true)
    }

    /// Open an existing catalog for inspection without creating files.
    pub fn open_read_only(root: &Path) -> Result<Self, Error> {
        let root = root.canonicalize()?;
        let db = Connection::open_with_flags(
            root.join("catalog.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        Self::connect(root, db, false)
    }

    fn connect(root: PathBuf, mut db: Connection, writable: bool) -> Result<Self, Error> {
        db.busy_timeout(Duration::from_secs(30))?;
        db.pragma_update(None, "foreign_keys", true)?;
        db.pragma_update(None, "cache_size", -2048)?;
        if writable {
            db.pragma_update(None, "synchronous", "EXTRA")?;
            let transaction = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
            match schema_version(&transaction)? {
                0 => transaction.execute_batch(CATALOG)?,
                CATALOG_VERSION => (),
                version => return Err(Error::Schema(version)),
            }
            transaction.commit()?;
            sync_dir(&root)?;
        } else {
            let version = schema_version(&db)?;
            if version != CATALOG_VERSION {
                return Err(Error::Schema(version));
            }
        }
        Ok(Self { root, db })
    }

    /// Stage a byte-for-byte snapshot and return its stable import identity.
    /// For a known remote import this performs no additional network request.
    pub fn stage(&mut self, spec: ImportSpec) -> Result<Import, Error> {
        self.stage_with_remote_limit(spec, DEFAULT_MAX_REMOTE_BYTES)
    }

    /// Limit bytes staged from a new remote response. Existing imports stay offline.
    pub fn stage_with_remote_limit(
        &mut self,
        mut spec: ImportSpec,
        max_remote_bytes: u64,
    ) -> Result<Import, Error> {
        validate_spec(&mut spec)?;
        let encoded = serde_json::to_string(&spec)?;
        let _remote_lock;
        let mut budget_remaining = REMOTE_STAGING_BUDGET;
        let mut snapshot = if let Source::Remote { sha256, .. } = &spec.source {
            let id = identity(&encoded, sha256);
            if let Some(import) = lookup(&self.db, &id)? {
                return Ok(import);
            }
            if max_remote_bytes == 0 {
                return Err(Error::Invalid(
                    "zero remote download limit requires a cached import",
                ));
            }
            _remote_lock = lock_remote(&self.root)?;
            if let Some(import) = lookup(&self.db, &id)? {
                return Ok(import);
            }
            let pending = self.root.join(REMOTE_PENDING);
            match fs::remove_file(&pending) {
                Ok(()) => (),
                Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
            let transaction = self
                .db
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            budget_remaining = available_remote_bytes(&self.root, &transaction)?;
            transaction.commit()?;
            if budget_remaining == 0 {
                return Err(Error::RemoteBudget);
            }
            tempfile::Builder::new()
                .prefix(REMOTE_PENDING)
                .rand_bytes(0)
                .tempfile_in(&self.root)?
        } else {
            tempfile::NamedTempFile::new_in(&self.root)?
        };
        let (digest, size) = match &spec.source {
            Source::Local { path } => {
                let source = File::open(path)?;
                if !source.metadata()?.is_file() {
                    return Err(Error::Invalid("local source must be a regular file"));
                }
                copy_snapshot(source, &mut snapshot, None)?
            }
            Source::Remote { url, sha256 } => {
                let response = ureq::Agent::config_builder()
                    .max_redirects(0)
                    .timeout_connect(Some(Duration::from_secs(30)))
                    .timeout_recv_body(Some(Duration::from_secs(86_400)))
                    .build()
                    .new_agent()
                    .get(url)
                    .call()
                    .map_err(|_| Error::Download)?;
                if response.status() != 200 {
                    return Err(Error::Download);
                }
                let result = copy_snapshot(
                    response.into_body().into_reader(),
                    &mut snapshot,
                    Some(max_remote_bytes.min(budget_remaining)),
                )
                .map_err(|error| match error {
                    Error::DownloadLimit { .. } if budget_remaining < max_remote_bytes => {
                        Error::RemoteBudget
                    }
                    error => error,
                })?;
                if &result.0 != sha256 {
                    return Err(Error::Checksum);
                }
                result
            }
        };
        snapshot.as_file().sync_all()?;
        let id = identity(&encoded, &digest);
        let dir = self.root.join(&id);
        let transaction = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(import) = lookup(&transaction, &id)? {
            return Ok(import);
        }
        private_dir_builder().recursive(true).create(&dir)?;
        snapshot
            .persist(dir.join(SNAPSHOT))
            .map_err(|error| error.error)?;
        sync_dir(&dir)?;
        sync_dir(&self.root)?;
        transaction.execute(
            "INSERT INTO imports(id,spec,source_sha256,source_bytes,document_schema)
             VALUES (?1,?2,?3,?4,?5)",
            params![id, encoded, digest, size, DOCUMENT_SCHEMA_VERSION],
        )?;
        transaction.commit()?;
        self.inspect(&id)
    }

    pub fn inspect(&self, id: &str) -> Result<Import, Error> {
        validate_id(id)?;
        lookup(&self.db, id)?.ok_or(Error::Unknown)
    }

    /// Read one committed shard descriptor. Sequence numbers start at zero.
    pub fn shard(&self, id: &str, sequence: u64) -> Result<Option<Shard>, Error> {
        self.inspect(id)?;
        let path = shard_path(&self.root.join(id), sequence);
        let result = self
            .db
            .query_row(
                "SELECT first_row,row_count FROM shards WHERE import_id=?1 AND sequence=?2",
                params![id, sequence],
                |row| {
                    Ok(Shard {
                        sequence,
                        first_row: row.get(0)?,
                        row_count: row.get(1)?,
                        path,
                    })
                },
            )
            .optional()?;
        if let Some(shard) = &result {
            fs::metadata(&shard.path)?;
        }
        Ok(result)
    }

    /// Resume at the last committed shard. The callback can pause between commits.
    pub fn resume(
        &mut self,
        id: &str,
        mut progress: impl FnMut(&Import) -> ControlFlow<()>,
    ) -> Result<Import, Error> {
        validate_id(id)?;
        let mut verified = None;
        loop {
            let import = self.advance(id, &mut verified)?;
            if import.complete || progress(&import).is_break() {
                return Ok(import);
            }
        }
    }

    fn advance(
        &mut self,
        id: &str,
        verified: &mut Option<VerifiedSnapshot>,
    ) -> Result<Import, Error> {
        let dir = self.root.join(id);
        let transaction = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut import = lookup(&transaction, id)?.ok_or(Error::Unknown)?;
        let snapshot = dir.join(SNAPSHOT);
        if import.complete {
            remove_snapshot(&snapshot);
            return Ok(import);
        }

        if verified.is_none() {
            *verified = Some(VerifiedSnapshot::open(&snapshot, &import)?);
        }
        let input = verified.as_mut().expect("snapshot was verified");
        input.position(import.byte_offset)?;
        let batch = match documents::read(input, &import) {
            Ok(batch) => batch,
            Err(Error::Io(error))
                if error.get_ref().is_some_and(|cause| {
                    matches!(cause.downcast_ref::<Error>(), Some(Error::Snapshot))
                }) =>
            {
                return Err(Error::Snapshot);
            }
            Err(error @ Error::Record { .. }) => {
                transaction.execute(
                    "UPDATE imports SET last_error=?2 WHERE id=?1",
                    params![id, error.to_string()],
                )?;
                transaction.commit()?;
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        let count = batch.records.num_rows() as u64;
        if count != 0 {
            documents::publish(&dir, &shard_path(&dir, import.shards), &batch.records)?;
            transaction.execute(
                "INSERT INTO shards(import_id,sequence,first_row,row_count) VALUES (?1,?2,?3,?4)",
                params![id, import.shards, import.rows, count],
            )?;
            import.shards += 1;
        }
        import.rows += count;
        import.byte_offset = batch.offset;
        import.complete = import.byte_offset == import.source_bytes;
        import.last_error = None;
        transaction.execute(
            "UPDATE imports SET byte_offset=?2,rows=?3,shards=?4,complete=?5,last_error=NULL WHERE id=?1",
            params![id, import.byte_offset, import.rows, import.shards, import.complete],
        )?;
        transaction.commit()?;
        if import.complete {
            remove_snapshot(&snapshot);
        }
        Ok(import)
    }
}

fn lookup(db: &Connection, id: &str) -> Result<Option<Import>, Error> {
    let import = db.query_row(
        "SELECT spec,source_sha256,source_bytes,document_schema,byte_offset,rows,shards,complete,last_error
         FROM imports WHERE id=?1",
        [id],
        |row| {
            let encoded: String = row.get(0)?;
            let spec = serde_json::from_str(&encoded).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error))
            })?;
            Ok(Import {
                id: id.to_owned(), spec,
                source_sha256: row.get(1)?, source_bytes: row.get(2)?, document_schema: row.get(3)?,
                byte_offset: row.get(4)?, rows: row.get(5)?, shards: row.get(6)?,
                complete: row.get(7)?, last_error: row.get(8)?,
            })
        },
    ).optional()?;
    if let Some(import) = &import
        && import.document_schema != DOCUMENT_SCHEMA_VERSION
    {
        return Err(Error::Schema(import.document_schema));
    }
    Ok(import)
}

fn schema_version(db: &Connection) -> rusqlite::Result<i64> {
    db.pragma_query_value(None, "user_version", |row| row.get(0))
}

pub(crate) fn validate_id(id: &str) -> Result<(), Error> {
    if id.len() == 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        Ok(())
    } else {
        Err(Error::Invalid("expected a lowercase SHA-256 identity"))
    }
}

fn validate_spec(spec: &mut ImportSpec) -> Result<(), Error> {
    if spec.dataset.trim().is_empty()
        || spec
            .revision
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        || spec
            .license
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        || matches!(spec.license_status, LicenseStatus::Declared) && spec.license.is_none()
    {
        return Err(Error::Invalid(
            "dataset, revision and license metadata must be nonempty when provided",
        ));
    }
    match &mut spec.source {
        Source::Local { path } => {
            if !fs::metadata(&path)?.is_file() {
                return Err(Error::Invalid("local source must be a regular file"));
            }
            *path = path.canonicalize()?;
        }
        Source::Remote { url, sha256 } => {
            let parsed = url::Url::parse(url).map_err(|_| Error::Invalid("invalid dataset URL"))?;
            if !matches!(parsed.scheme(), "http" | "https")
                || parsed.host().is_none()
                || !parsed.username().is_empty()
                || parsed.password().is_some()
                || parsed.query().is_some()
                || parsed.fragment().is_some()
            {
                return Err(Error::Invalid(
                    "remote source requires an HTTP(S) URL without credentials, query or fragment",
                ));
            }
            *url = parsed.to_string();
            sha256.make_ascii_lowercase();
            validate_id(sha256)?;
        }
    }
    Ok(())
}

struct RemoteLock(File);

impl Drop for RemoteLock {
    fn drop(&mut self) {
        // An overlapping fork may briefly retain the descriptor before exec closes it.
        let _ = self.0.unlock();
    }
}

fn lock_remote(root: &Path) -> Result<RemoteLock, Error> {
    let lock = private_file_options()
        .write(true)
        .read(true)
        .create(true)
        .truncate(false)
        .open(root.join(".remote.lock"))?;
    match lock.try_lock() {
        Ok(()) => Ok(RemoteLock(lock)),
        Err(fs::TryLockError::WouldBlock) => Err(Error::RemoteBusy),
        Err(fs::TryLockError::Error(error)) => Err(error.into()),
    }
}

fn available_remote_bytes(root: &Path, db: &Connection) -> Result<u64, Error> {
    let mut remaining = REMOTE_STAGING_BUDGET;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir()
            || validate_id(&entry.file_name().to_string_lossy()).is_err()
        {
            continue;
        }
        let path = entry.path().join(SNAPSHOT);
        match fs::metadata(&path) {
            Ok(metadata) => {
                let cataloged = db.query_row(
                    "SELECT EXISTS(SELECT 1 FROM imports WHERE id=?1)",
                    [entry.file_name().to_string_lossy().as_ref()],
                    |row| row.get::<_, bool>(0),
                )?;
                if cataloged {
                    remaining = remaining.saturating_sub(metadata.len());
                } else {
                    // A crash after rename but before catalog commit left an unacknowledged snapshot.
                    fs::remove_file(&path)?;
                    sync_dir(&entry.path())?;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(remaining)
}

fn copy_snapshot(
    mut source: impl Read,
    mut sink: impl Write,
    limit: Option<u64>,
) -> Result<(String, u64), Error> {
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    let mut size = 0;
    loop {
        let capacity = limit.map_or(buffer.len(), |limit| {
            (limit - size).saturating_add(1).min(buffer.len() as u64) as usize
        });
        let read = match source.read(&mut buffer[..capacity]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if read == 0 {
            break;
        }
        if let Some(limit) = limit
            && read as u64 > limit - size
        {
            return Err(Error::DownloadLimit { limit });
        }
        hash.update(&buffer[..read]);
        sink.write_all(&buffer[..read])?;
        size += read as u64;
    }
    Ok((format!("{:x}", hash.finalize()), size))
}

fn identity(spec: &str, digest: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"bde-jsonl-documents-v1\0");
    hash.update(digest);
    hash.update(spec);
    format!("{:x}", hash.finalize())
}

pub(crate) fn shard_path(dir: &Path, sequence: u64) -> PathBuf {
    dir.join(format!("{sequence:020}.parquet"))
}

fn remove_snapshot(path: &Path) {
    // A retained snapshot is harmless after the durable completion commit.
    let _ = fs::remove_file(path);
}

pub(crate) fn durable_dir(root: &Path) -> Result<PathBuf, Error> {
    let absolute = std::path::absolute(root)?;
    let existing = absolute
        .ancestors()
        .find(|path| path.is_dir())
        .ok_or(Error::Invalid("data directory has no accessible parent"))?;
    private_dir_builder().recursive(true).create(&absolute)?;
    for path in absolute.ancestors() {
        sync_dir(path)?;
        if path == existing {
            break;
        }
    }
    let root = absolute.canonicalize()?;
    require_private_dir(&root)?;
    Ok(root)
}

#[cfg(unix)]
pub(crate) fn sync_dir(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
pub(crate) fn sync_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub(crate) fn private_dir_builder() -> fs::DirBuilder {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
}

pub(crate) fn private_file_options() -> fs::OpenOptions {
    let mut options = fs::OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
}

pub(crate) fn create_pending_shard(path: &Path) -> io::Result<File> {
    // The writer owns this sequence. Discard stale staging files before writing new data.
    match fs::remove_file(path) {
        Ok(()) => (),
        Err(error) if error.kind() == io::ErrorKind::NotFound => (),
        Err(error) => return Err(error),
    }
    private_file_options()
        .write(true)
        .create_new(true)
        .open(path)
}

pub(crate) fn open_catalog(path: &Path) -> Result<Connection, Error> {
    private_file_options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    Ok(Connection::open(path)?)
}

pub(crate) fn require_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "BDE needs an owner-only directory on Unix (chmod go-rwx on the data or export root)",
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_lock_releases_with_a_duplicate_descriptor_still_open() {
        let root = tempfile::tempdir().unwrap();
        let first = lock_remote(root.path()).unwrap();
        // A fork before exec retains the same open file description, like this duplicate.
        let inherited = first.0.try_clone().unwrap();
        assert!(matches!(lock_remote(root.path()), Err(Error::RemoteBusy)));
        drop(first);
        let second = lock_remote(root.path()).unwrap();
        drop(inherited);
        assert!(matches!(lock_remote(root.path()), Err(Error::RemoteBusy)));
        drop(second);
    }
}
