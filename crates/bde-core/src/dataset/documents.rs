use super::{DOCUMENT_SCHEMA_VERSION, Error, Import, create_pending_shard, sync_dir};
use arrow_array::{RecordBatch, UInt64Array, builder::StringBuilder};
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression, ZstdLevel},
    file::properties::WriterProperties,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read},
    path::Path,
    sync::Arc,
};

const MAX_RECORD_BYTES: u64 = 1024 * 1024;
const TARGET_SHARD_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SHARD_ROWS: usize = 4096;

pub struct Batch {
    pub records: RecordBatch,
    pub offset: u64,
}

pub fn read(input: impl Read, import: &Import) -> Result<Batch, Error> {
    let mut input = BufReader::new(input);
    let mut line = Vec::new();
    let mut ids = StringBuilder::new();
    let mut original_ids = StringBuilder::new();
    let mut texts = StringBuilder::new();
    let mut hashes = StringBuilder::new();
    let mut metadata = StringBuilder::new();
    let mut source_rows = Vec::new();
    let mut offset = import.byte_offset;
    while source_rows.len() < MAX_SHARD_ROWS && offset - import.byte_offset < TARGET_SHARD_BYTES {
        let row = import.rows + source_rows.len() as u64 + 1;
        let invalid = |reason| Error::Record {
            row,
            offset,
            reason,
        };
        line.clear();
        let bytes = input
            .by_ref()
            .take(MAX_RECORD_BYTES + 1)
            .read_until(b'\n', &mut line)? as u64;
        if bytes == 0 {
            if offset != import.source_bytes {
                return Err(Error::Snapshot);
            }
            break;
        }
        if bytes > MAX_RECORD_BYTES {
            return Err(invalid("record exceeds 1 MiB"));
        }
        let value: Value = serde_json::from_slice(&line).map_err(|_| invalid("malformed JSON"))?;
        let Value::Object(mut value) = value else {
            return Err(invalid("expected a JSON object"));
        };
        let Some(Value::String(text)) = value.remove("text") else {
            return Err(invalid("expected a string text field"));
        };
        match value.get("id") {
            Some(Value::String(id)) => original_ids.append_value(id),
            Some(Value::Number(id)) => original_ids.append_value(id.to_string()),
            None | Some(Value::Null) => original_ids.append_null(),
            _ => return Err(invalid("id must be a string, number or null")),
        }
        ids.append_value(format!("{}:{row}", import.id));
        hashes.append_value(format!("{:x}", Sha256::digest(text.as_bytes())));
        texts.append_value(text);
        metadata.append_value(serde_json::to_string(&value)?);
        source_rows.push(row);
        offset += bytes;
    }
    if offset > import.source_bytes {
        return Err(Error::Snapshot);
    }
    let schema = Schema::new_with_metadata(
        vec![
            Field::new("document_id", DataType::Utf8, false),
            Field::new("original_id", DataType::Utf8, true),
            Field::new("text", DataType::Utf8, false),
            Field::new("content_sha256", DataType::Utf8, false),
            Field::new("source_metadata_json", DataType::Utf8, false),
            Field::new("source_row", DataType::UInt64, false),
        ],
        HashMap::from([
            (
                "bde.document_schema".into(),
                DOCUMENT_SCHEMA_VERSION.to_string(),
            ),
            ("bde.import_id".into(), import.id.clone()),
        ]),
    );
    let records = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(ids.finish()),
            Arc::new(original_ids.finish()),
            Arc::new(texts.finish()),
            Arc::new(hashes.finish()),
            Arc::new(metadata.finish()),
            Arc::new(UInt64Array::from(source_rows)),
        ],
    )?;
    Ok(Batch { records, offset })
}

pub fn publish(dir: &Path, path: &Path, records: &RecordBatch) -> Result<(), Error> {
    // The caller owns the output sequence through a transaction or job lock. Only this uncommitted
    // sequence may be overwritten after a crash.
    let staged = dir.join("pending.parquet");
    let file = create_pending_shard(&staged)?;
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_dictionary_enabled(false)
        .build();
    let mut writer = ArrowWriter::try_new(file, records.schema(), Some(properties))?;
    writer.write(records)?;
    writer.into_inner()?.sync_all()?;
    std::fs::rename(staged, path)?;
    sync_dir(dir)?;
    Ok(())
}
