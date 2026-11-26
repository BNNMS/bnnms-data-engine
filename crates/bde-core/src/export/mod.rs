//! Stream audited finalized corpus members into portable, verifiable bundles.
mod parquet;

use crate::{
    corpus::{self, Candidate, Catalog, Content, Manifest, Reference},
    dataset,
    generation::Origin,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

pub const SCHEMA_VERSION: u32 = 1;
const STATE: &str = ".bde-export.json";
const LOCK: &str = ".bde-export.lock";
const TEMP_PREFIX: &str = ".bde-export-tmp-";
const MANIFEST: &str = "manifest.json";
const INVENTORY: &str = "files.jsonl";
const DATA: &str = "data";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Jsonl,
    Parquet,
}

impl std::str::FromStr for Format {
    type Err = corpus::Error;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "jsonl" => Ok(Self::Jsonl),
            "parquet" => Ok(Self::Parquet),
            _ => Err(corpus::Error::Invalid(
                "export format must be jsonl or parquet",
            )),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub schema: u32,
    pub corpus: Manifest,
    pub format: Format,
    pub files: u64,
    pub rows: u64,
    pub data_bytes: u64,
    pub inventory_sha256: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    schema: u32,
    version: String,
    format: Format,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEntry {
    path: String,
    rows: u64,
    bytes: u64,
    sha256: String,
}

#[derive(Serialize)]
struct Row {
    corpus_version: String,
    source_id: String,
    #[serde(flatten)]
    reference: Reference,
    synthetic: bool,
    text: Option<String>,
    payload: Option<serde_json::Value>,
    document_id: Option<String>,
    token_count: Option<u64>,
    origin: Option<Origin>,
}

impl Row {
    fn new(
        version: &str,
        source_id: &str,
        reference: Reference,
        candidate: Candidate,
    ) -> Result<Self, corpus::Error> {
        let (text, payload) = match candidate.content {
            Content::Text(text) => (Some(text), None),
            Content::Structured(value) => (None, Some(value)),
            Content::GenerationError => {
                return Err(corpus::Error::Integrity(
                    "generation error selected for export",
                ));
            }
        };
        Ok(Self {
            corpus_version: version.into(),
            source_id: source_id.into(),
            reference,
            synthetic: payload.is_some(),
            text,
            payload,
            document_id: candidate.document_id,
            token_count: candidate.tokens,
            origin: candidate.origin,
        })
    }
}

fn relative_path(format: Format, sequence: u64) -> String {
    match format {
        Format::Jsonl => "data/records.jsonl".into(),
        Format::Parquet => format!("data/part-{sequence:012}.parquet"),
    }
}

/// Publish atomically by writing the manifest last. An interrupted bundle can
/// be restarted with the same version, format, and destination.
pub fn write_bundle(
    catalog: &Catalog,
    version: &str,
    format: Format,
    destination: &Path,
) -> Result<Bundle, corpus::Error> {
    write_bundle_with_progress(catalog, version, format, destination, |_| {})
}

/// Report staged rows. A published bundle becomes visible only on successful completion.
pub fn write_bundle_with_progress(
    catalog: &Catalog,
    version: &str,
    format: Format,
    destination: &Path,
    mut progress: impl FnMut(u64),
) -> Result<Bundle, corpus::Error> {
    let manifest = catalog.manifest(version)?;
    let state = State {
        schema: SCHEMA_VERSION,
        version: version.into(),
        format,
    };
    let root = reserve(destination)?;
    check_initial_directory(&root)?;
    let lock_path = root.join(LOCK);
    regular_if_present(&lock_path)?;
    let lock = dataset::private_file_options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    match lock.try_lock() {
        Ok(()) => (),
        Err(fs::TryLockError::WouldBlock) => {
            return Err(corpus::Error::Invalid("export is already running"));
        }
        Err(fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    check_initial_directory(&root)?;
    if regular_if_present(&root.join(STATE))? {
        if read_json::<State>(&root.join(STATE))? != state {
            return Err(corpus::Error::Invalid(
                "output belongs to a different corpus version or format",
            ));
        }
    } else {
        atomic_json(&root, STATE, &state)?;
    }
    if regular_if_present(&root.join(MANIFEST))? {
        let bundle = check_bundle(&root)?;
        if bundle.corpus.version != version || bundle.format != format {
            return Err(corpus::Error::Integrity(
                "published bundle does not match its export state",
            ));
        }
        dataset::sync_dir(&root)?;
        return Ok(bundle);
    }

    clear_incomplete(&root, format)?;
    let dir = root.join(DATA);
    dataset::private_dir_builder().create(&dir)?;
    let mut inventory = Inventory::new(&root)?;
    let mut jsonl = None;
    let mut parquet = None;
    if format == Format::Jsonl {
        jsonl = Some(BufWriter::new(create(
            &root.join(relative_path(format, 0)),
        )?));
    } else {
        parquet = Some(parquet::Writer::new(&root, version));
    }
    let mut count = 0;
    let audited = catalog.visit_members(version, |reference, candidate| {
        let source = manifest
            .sources
            .get(reference.source)
            .ok_or(corpus::Error::Integrity("invalid source index"))?;
        let row = Row::new(version, source.input.source.id(), reference, candidate)?;
        if let Some(writer) = &mut jsonl {
            serde_json::to_writer(&mut *writer, &row)?;
            writer.write_all(b"\n")?;
        }
        if let Some(writer) = &mut parquet {
            writer.push(row, &mut inventory)?;
        }
        count += 1;
        progress(count);
        Ok(())
    })?;
    if let Some(mut writer) = jsonl {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        inventory.add(relative_path(format, 0), count)?;
    }
    if let Some(writer) = parquet {
        writer.finish(&mut inventory)?;
    }
    dataset::sync_dir(&dir)?;
    let bundle = inventory.finish(audited, format)?;
    if bundle.rows != count {
        return Err(corpus::Error::Integrity(
            "export inventory row count mismatch",
        ));
    }
    atomic_json(&root, MANIFEST, &bundle)?;
    Ok(bundle)
}

/// Check a completed export without reading the original catalog or invoking inference.
pub fn check_bundle(root: &Path) -> Result<Bundle, corpus::Error> {
    let bundle: Bundle = read_json(&root.join(MANIFEST))?;
    if bundle.schema != SCHEMA_VERSION
        || bundle.rows != bundle.corpus.statistics.selected
        || bundle.files == 0
        || bundle.format == Format::Jsonl && bundle.files != 1
    {
        return Err(corpus::Error::Integrity("invalid export manifest"));
    }
    dataset::validate_id(&bundle.corpus.version)?;
    let data = root.join(DATA);
    if !fs::symlink_metadata(data)?.is_dir() {
        return Err(corpus::Error::Integrity(
            "export data path is not a directory",
        ));
    }
    let actual_file_count =
        fs::read_dir(root.join(DATA))?.try_fold(0_u64, |count, entry| entry.map(|_| count + 1))?;
    if actual_file_count != bundle.files {
        return Err(corpus::Error::Integrity(
            "export data directory file count mismatch",
        ));
    }
    let mut file = open_regular(&root.join(INVENTORY))?;
    if checksum(&mut file)?.0 != bundle.inventory_sha256 {
        return Err(corpus::Error::Integrity(
            "export inventory checksum mismatch",
        ));
    }
    let mut reader = BufReader::new(file);
    let mut bytes = 0_u64;
    let mut rows = 0_u64;
    let mut count = 0_u64;
    let mut line = Vec::new();
    loop {
        line.clear();
        let length = reader.by_ref().take(4097).read_until(b'\n', &mut line)?;
        if length == 0 {
            break;
        }
        if length > 4096 || line.last() != Some(&b'\n') || count >= bundle.files {
            return Err(corpus::Error::Integrity("invalid export inventory framing"));
        }
        let entry: FileEntry = serde_json::from_slice(&line)?;
        if entry.path != relative_path(bundle.format, count) {
            return Err(corpus::Error::Integrity("unexpected export file path"));
        }
        let (digest, actual_bytes) = checksum(&mut open_regular(&root.join(&entry.path))?)?;
        if digest != entry.sha256 || actual_bytes != entry.bytes {
            return Err(corpus::Error::Integrity(
                "export data checksum or size mismatch",
            ));
        }
        bytes = bytes
            .checked_add(entry.bytes)
            .ok_or(corpus::Error::Integrity("export byte total overflow"))?;
        rows = rows
            .checked_add(entry.rows)
            .ok_or(corpus::Error::Integrity("export row total overflow"))?;
        count += 1;
    }
    if (count, rows, bytes) != (bundle.files, bundle.rows, bundle.data_bytes) {
        return Err(corpus::Error::Integrity("export inventory totals mismatch"));
    }
    Ok(bundle)
}

struct Inventory {
    root: PathBuf,
    writer: BufWriter<File>,
    files: u64,
    rows: u64,
    bytes: u64,
}

impl Inventory {
    fn new(root: &Path) -> io::Result<Self> {
        Ok(Self {
            root: root.into(),
            writer: BufWriter::new(create(&root.join(INVENTORY))?),
            files: 0,
            rows: 0,
            bytes: 0,
        })
    }

    fn add(&mut self, path: String, rows: u64) -> Result<(), corpus::Error> {
        let (sha256, bytes) = checksum(&mut open_regular(&self.root.join(&path))?)?;
        serde_json::to_writer(
            &mut self.writer,
            &FileEntry {
                path,
                rows,
                bytes,
                sha256,
            },
        )?;
        self.writer.write_all(b"\n")?;
        self.files += 1;
        self.rows += rows;
        self.bytes += bytes;
        Ok(())
    }

    fn finish(mut self, corpus: Manifest, format: Format) -> Result<Bundle, corpus::Error> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        let (inventory_sha256, _) = checksum(&mut open_regular(&self.root.join(INVENTORY))?)?;
        Ok(Bundle {
            schema: SCHEMA_VERSION,
            corpus,
            format,
            files: self.files,
            rows: self.rows,
            data_bytes: self.bytes,
            inventory_sha256,
        })
    }
}

fn reserve(destination: &Path) -> Result<PathBuf, corpus::Error> {
    let absolute = std::path::absolute(destination)?;
    let parent = absolute.parent().ok_or(corpus::Error::Invalid(
        "output must have a parent directory",
    ))?;
    match dataset::private_dir_builder().create(&absolute) {
        Ok(()) => dataset::sync_dir(parent)?,
        Err(error)
            if error.kind() == io::ErrorKind::AlreadyExists
                && fs::symlink_metadata(&absolute)?.is_dir() => {}
        Err(error) => return Err(error.into()),
    }
    dataset::require_private_dir(&absolute)?;
    Ok(absolute)
}

fn check_initial_directory(root: &Path) -> Result<(), corpus::Error> {
    if regular_if_present(&root.join(STATE))? {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        if !entry.file_type()?.is_file()
            || !(name == LOCK || name.to_string_lossy().starts_with(TEMP_PREFIX))
        {
            return Err(corpus::Error::Invalid(
                "output must be empty or owned by this export",
            ));
        }
    }
    Ok(())
}

fn clear_incomplete(root: &Path, format: Format) -> Result<(), corpus::Error> {
    let dir = root.join(DATA);
    match fs::symlink_metadata(&dir) {
        Ok(metadata) if metadata.is_dir() => {
            // Validate the entire owned directory before unlinking any staged file.
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let name = entry.file_name();
                let name = name
                    .to_str()
                    .ok_or(corpus::Error::Invalid("unexpected staged filename"))?;
                let valid = match format {
                    Format::Jsonl => name == "records.jsonl",
                    Format::Parquet => name
                        .strip_prefix("part-")
                        .and_then(|name| name.strip_suffix(".parquet"))
                        .is_some_and(|part| {
                            part.len() == 12 && part.bytes().all(|byte| byte.is_ascii_digit())
                        }),
                };
                if !valid || !entry.file_type()?.is_file() {
                    return Err(corpus::Error::Invalid(
                        "unexpected entry in staged export data",
                    ));
                }
            }
            for entry in fs::read_dir(&dir)? {
                fs::remove_file(entry?.path())?;
            }
            fs::remove_dir(dir)?;
        }
        Ok(_) => {
            return Err(corpus::Error::Invalid(
                "invalid staged export data directory",
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.into()),
    }
    if regular_if_present(&root.join(INVENTORY))? {
        fs::remove_file(root.join(INVENTORY))?;
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(TEMP_PREFIX)
            && entry.file_type()?.is_file()
        {
            fs::remove_file(entry.path())?;
        }
    }
    dataset::sync_dir(root)?;
    Ok(())
}

fn create(path: &Path) -> io::Result<File> {
    dataset::private_file_options()
        .write(true)
        .create_new(true)
        .open(path)
}

fn regular_if_present(path: &Path) -> Result<bool, corpus::Error> {
    match fs::symlink_metadata(path) {
        Ok(value) if value.is_file() => Ok(true),
        Ok(_) => Err(corpus::Error::Invalid("expected a regular export file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn open_regular(path: &Path) -> Result<File, corpus::Error> {
    if !regular_if_present(path)? {
        return Err(io::Error::new(io::ErrorKind::NotFound, "required export file missing").into());
    }
    Ok(File::open(path)?)
}

const MAX_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, corpus::Error> {
    let mut data = Vec::new();
    open_regular(path)?
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(corpus::Error::Integrity(
            "export manifest exceeds size limit",
        ));
    }
    Ok(serde_json::from_slice(&data)?)
}

fn atomic_json(root: &Path, name: &str, data: &impl Serialize) -> Result<(), corpus::Error> {
    let mut file = tempfile::Builder::new()
        .prefix(TEMP_PREFIX)
        .tempfile_in(root)?;
    let bytes = serde_json::to_vec_pretty(data)?;
    if bytes.len() as u64 + 1 > MAX_MANIFEST_BYTES {
        return Err(corpus::Error::Invalid("export manifest exceeds size limit"));
    }
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    file.as_file().sync_all()?;
    file.persist_noclobber(root.join(name))
        .map_err(|error| error.error)?;
    dataset::sync_dir(root)?;
    Ok(())
}

fn checksum(file: &mut File) -> io::Result<(String, u64)> {
    let mut buf = [0; 65536];
    let mut hash = Sha256::new();
    let mut bytes = 0;
    loop {
        let count = file.read(&mut buf)?;
        if count == 0 {
            break;
        }
        hash.update(&buf[..count]);
        bytes += count as u64;
    }
    file.seek(SeekFrom::Start(0))?;
    Ok((format!("{:x}", hash.finalize()), bytes))
}
