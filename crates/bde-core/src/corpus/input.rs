use super::{Candidate, Content, Error, Source, digest};
use crate::{
    dataset::Store,
    generation::{self, GenerationStore},
    processing::Processor,
};
use arrow_array::{Array, RecordBatch, StringArray, UInt64Array};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Descriptor {
    pub source: Source,
    pub input_schema: u32,
    pub shards: u64,
    pub rows: u64,
    pub upstream: Option<String>,
    pub tokenizer: Option<String>,
}

pub enum Input {
    Chunks(Processor, Descriptor),
    Synthetic(GenerationStore, Descriptor, Box<generation::Spec>),
}

impl Input {
    pub fn open(root: &Path, source: &Source) -> Result<Self, Error> {
        match source {
            Source::Chunks { id } => {
                let store = Processor::open_read_only(root)?;
                let job = store.inspect(id)?;
                if !job.complete {
                    return Err(Error::Invalid("processing job must be complete"));
                }
                Ok(Self::Chunks(
                    store,
                    Descriptor {
                        source: source.clone(),
                        input_schema: job.chunk_schema,
                        shards: job.next_shard,
                        rows: job.chunks,
                        upstream: Some(job.import_id),
                        tokenizer: Some(job.tokenizer),
                    },
                ))
            }
            Source::Synthetic { id } => {
                let store = GenerationStore::open_read_only(root)?;
                let job = store.inspect(id)?;
                if !job.complete {
                    return Err(Error::Invalid("generation job must be complete"));
                }
                let upstream = match &job.spec.policy.source {
                    generation::Source::Grounded { processing_id, .. } => {
                        Some(processing_id.clone())
                    }
                    generation::Source::Independent { .. } => None,
                };
                Ok(Self::Synthetic(
                    store,
                    Descriptor {
                        source: source.clone(),
                        input_schema: job.schema,
                        shards: job.shards,
                        rows: job.total,
                        upstream,
                        tokenizer: None,
                    },
                    Box::new(job.spec),
                ))
            }
        }
    }

    pub fn descriptor(&self) -> &Descriptor {
        match self {
            Self::Chunks(_, value) | Self::Synthetic(_, value, _) => value,
        }
    }

    pub fn path(&self, seq: u64) -> Result<(PathBuf, Option<(u64, u64)>), Error> {
        let id = self.descriptor().source.id();
        match self {
            Self::Chunks(store, _) => Ok((
                store
                    .shard(id, seq)?
                    .ok_or(Error::Integrity("missing chunk shard"))?,
                None,
            )),
            Self::Synthetic(store, _, _) => {
                let shard = store
                    .shard(id, seq)?
                    .ok_or(Error::Integrity("missing synthetic shard"))?;
                Ok((shard.path, Some((shard.first_ordinal, shard.rows))))
            }
        }
    }

    /// Project only required columns and keep at most one bounded Arrow batch resident.
    pub fn walk(
        &self,
        seq: u64,
        hash_file: bool,
        mut visit: impl FnMut(u64, Option<u64>, Candidate) -> Result<(), Error>,
    ) -> Result<Option<String>, Error> {
        let (path, manifest) = self.path(seq)?;
        let mut file = File::open(path)?;
        let hash = if hash_file {
            Some(file_digest(&mut file)?)
        } else {
            None
        };
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let synthetic = matches!(self, Self::Synthetic(..));
        let (id_key, schema_key) = if synthetic {
            ("bde.generation_id", "bde.synthetic_schema")
        } else {
            ("bde.processing_id", "bde.chunk_schema")
        };
        let info = self.descriptor();
        let metadata = reader.schema().metadata();
        if metadata.get(id_key).map(String::as_str) != Some(info.source.id())
            || metadata
                .get(schema_key)
                .and_then(|value| value.parse::<u32>().ok())
                != Some(info.input_schema)
        {
            return Err(Error::Integrity(
                "source shard ownership or schema mismatch",
            ));
        }
        let total = u64::try_from(reader.metadata().file_metadata().num_rows())
            .map_err(|_| Error::Integrity("invalid source shard row count"))?;
        if manifest.is_some_and(|(_, rows)| rows != total) {
            return Err(Error::Integrity("synthetic manifest row count mismatch"));
        }
        let reader = if synthetic {
            reader
        } else {
            let fields = ProjectionMask::columns(
                reader.parquet_schema(),
                [
                    "chunk_id",
                    "text",
                    "content_sha256",
                    "token_count",
                    "document_id",
                ],
            );
            reader.with_projection(fields)
        };
        let mut row = 0;
        let prefix = format!("{}:", info.source.id());
        for batch in reader.with_batch_size(16).build()? {
            let batch = batch?;
            if let Some((first, _)) = manifest {
                for value in generation::store::decode(&batch)? {
                    let ordinal = first + row;
                    if !value.synthetic
                        || value.ordinal != ordinal
                        || value.id != format!("{}:{ordinal}", info.source.id())
                    {
                        return Err(Error::Integrity("synthetic record identity mismatch"));
                    }
                    let content = match value.outcome {
                        generation::Outcome::Output(payload) => Content::Structured(payload),
                        generation::Outcome::Error(_) => Content::GenerationError,
                    };
                    visit(
                        row,
                        Some(ordinal),
                        Candidate {
                            id: value.id,
                            declared_sha256: value.content_sha256,
                            content,
                            tokens: None,
                            document_id: None,
                            origin: Some(value.origin),
                        },
                    )?;
                    row += 1;
                }
            } else {
                let ids: &StringArray = column(&batch, "chunk_id")?;
                let texts: &StringArray = column(&batch, "text")?;
                let hashes: &StringArray = column(&batch, "content_sha256")?;
                let tokens: &UInt64Array = column(&batch, "token_count")?;
                let documents: &StringArray = column(&batch, "document_id")?;
                for index in 0..batch.num_rows() {
                    if !ids.value(index).starts_with(&prefix) {
                        return Err(Error::Integrity("chunk identity mismatch"));
                    }
                    visit(
                        row,
                        None,
                        Candidate {
                            id: ids.value(index).into(),
                            declared_sha256: Some(hashes.value(index).into()),
                            content: Content::Text(texts.value(index).into()),
                            tokens: Some(tokens.value(index)),
                            document_id: Some(documents.value(index).into()),
                            origin: None,
                        },
                    )?;
                    row += 1;
                }
            }
        }
        if row != total {
            return Err(Error::Integrity("source row count mismatch"));
        }
        Ok(hash)
    }
}

fn column<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T, Error> {
    batch
        .column_by_name(name)
        .and_then(|value| value.as_any().downcast_ref::<T>())
        .filter(|value| value.null_count() == 0)
        .ok_or(Error::Integrity("invalid source column"))
}

pub fn file_digest(file: &mut File) -> Result<String, Error> {
    let mut payload = [0u8; 64 * 1024];
    let mut hash = Sha256::new();
    loop {
        let bytes = file.read(&mut payload)?;
        if bytes == 0 {
            break;
        }
        hash.update(&payload[..bytes]);
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportProvenance {
    pub id: String,
    pub dataset: String,
    pub revision: Option<String>,
    pub license: Option<String>,
    pub license_status: crate::dataset::LicenseStatus,
    pub source_sha256: String,
}

pub fn import_provenance(root: &Path, descriptor: &Descriptor) -> Result<ImportProvenance, Error> {
    let id = descriptor
        .upstream
        .as_ref()
        .ok_or(Error::Integrity("missing import identity"))?;
    let import = Store::open_read_only(root)?.inspect(id)?;
    Ok(ImportProvenance {
        id: import.id,
        dataset: import.spec.dataset,
        revision: import.spec.revision,
        license: import.spec.license,
        license_status: import.spec.license_status,
        source_sha256: import.source_sha256,
    })
}

pub fn actual(candidate: &Candidate) -> Result<Option<(String, usize)>, Error> {
    Ok(match &candidate.content {
        Content::Text(text) => Some((digest(text.as_bytes()), text.len())),
        Content::Structured(value) => {
            let bytes = serde_json::to_vec(value)?;
            Some((digest(&bytes), bytes.len()))
        }
        Content::GenerationError => None,
    })
}
