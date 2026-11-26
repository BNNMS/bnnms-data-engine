use super::{Format, Inventory, Row, SCHEMA_VERSION, create, relative_path};
use crate::corpus;
use arrow_array::{BooleanArray, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression, ZstdLevel},
    file::{metadata::KeyValue, properties::WriterProperties},
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

const FILE_ROWS: u64 = 16_384;
const FILE_BYTES: usize = 32 * 1024 * 1024;
const GROUP_BYTES: usize = 4 * 1024 * 1024;
const BATCH_ROWS: usize = 16;

pub(super) struct Writer {
    root: PathBuf,
    version: String,
    schema: Arc<Schema>,
    active: Option<Part>,
    pending: Vec<Row>,
}

struct Part {
    writer: ArrowWriter<File>,
    path: String,
    rows: u64,
    bytes: usize,
}

impl Writer {
    pub fn new(root: &Path, version: &str) -> Self {
        let text = |name, nullable| Field::new(name, DataType::Utf8, nullable);
        let integer = |name, nullable| Field::new(name, DataType::UInt64, nullable);
        let schema = Schema::new(vec![
            text("corpus_version", false),
            text("source_id", false),
            integer("ordinal", false),
            integer("source", false),
            integer("shard", false),
            integer("row", false),
            text("record_id", false),
            text("content_sha256", false),
            text("status", false),
            Field::new("synthetic", DataType::Boolean, false),
            text("text", true),
            text("payload_json", true),
            text("document_id", true),
            integer("token_count", true),
            text("origin_json", true),
        ]);
        Self {
            root: root.into(),
            version: version.into(),
            schema: Arc::new(schema),
            active: None,
            pending: Vec::new(),
        }
    }

    fn start(&mut self, sequence: u64) -> Result<(), corpus::Error> {
        let path = relative_path(Format::Parquet, sequence);
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1024))
            .set_dictionary_enabled(false)
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_key_value_metadata(Some(vec![
                KeyValue::new("bde.export_schema".into(), Some(SCHEMA_VERSION.to_string())),
                KeyValue::new("bde.corpus_version".into(), Some(self.version.clone())),
            ]))
            .build();
        let writer = ArrowWriter::try_new(
            create(&self.root.join(&path))?,
            self.schema.clone(),
            Some(properties),
        )?;
        self.active = Some(Part {
            writer,
            path,
            rows: 0,
            bytes: 0,
        });
        Ok(())
    }

    pub fn push(&mut self, row: Row, inventory: &mut Inventory) -> Result<(), corpus::Error> {
        if self.active.is_none() {
            self.start(inventory.files)?;
        }
        let bytes = serde_json::to_vec(&row)?.len();
        let part = self.active.as_mut().expect("part opened");
        part.bytes += bytes;
        part.rows += 1;
        self.pending.push(row);
        let rotate = part.rows >= FILE_ROWS || part.bytes >= FILE_BYTES;
        if rotate {
            self.close_part(inventory)?;
        } else if self.pending.len() == BATCH_ROWS {
            self.flush_rows()?;
        }
        Ok(())
    }

    pub fn finish(mut self, inventory: &mut Inventory) -> Result<(), corpus::Error> {
        if self.active.is_none() && inventory.files == 0 {
            self.start(0)?;
        }
        if self.active.is_some() {
            self.close_part(inventory)?;
        }
        Ok(())
    }

    fn close_part(&mut self, inventory: &mut Inventory) -> Result<(), corpus::Error> {
        self.flush_rows()?;
        let part = self.active.take().expect("part opened");
        part.writer.into_inner()?.sync_all()?;
        inventory.add(part.path, part.rows)?;
        Ok(())
    }

    fn flush_rows(&mut self) -> Result<(), corpus::Error> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let rows = &self.pending;
        let string = |getter: fn(&Row) -> &str| {
            Arc::new(StringArray::from_iter_values(rows.iter().map(getter)))
        };
        let integer = |getter: fn(&Row) -> u64| {
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(getter)))
        };
        let optional = |getter: fn(&Row) -> Option<&str>| {
            Arc::new(StringArray::from_iter(rows.iter().map(getter)))
        };
        let json = |getter: fn(&Row) -> Result<Option<String>, serde_json::Error>| -> Result<_, corpus::Error> {
            Ok(Arc::new(StringArray::from_iter(rows.iter().map(getter).collect::<Result<Vec<_>,_>>()?)))
        };
        let batch = RecordBatch::try_new(
            self.schema.clone(),
            vec![
                string(|row| &row.corpus_version),
                string(|row| &row.source_id),
                integer(|row| row.reference.ordinal),
                integer(|row| row.reference.source as u64),
                integer(|row| row.reference.shard),
                integer(|row| row.reference.row),
                string(|row| &row.reference.record_id),
                string(|row| &row.reference.content_sha256),
                string(|row| match row.reference.status {
                    corpus::Status::Verified => "verified",
                    corpus::Status::Rejected => "rejected",
                    corpus::Status::Uncertain => "uncertain",
                    corpus::Status::Unverified => "unverified",
                }),
                Arc::new(BooleanArray::from_iter(
                    rows.iter().map(|row| Some(row.synthetic)),
                )),
                optional(|row| row.text.as_deref()),
                json(|row| row.payload.as_ref().map(serde_json::to_string).transpose())?,
                optional(|row| row.document_id.as_deref()),
                Arc::new(UInt64Array::from_iter(
                    rows.iter().map(|row| row.token_count),
                )),
                json(|row| row.origin.as_ref().map(serde_json::to_string).transpose())?,
            ],
        )?;
        let part = self.active.as_mut().expect("part opened");
        part.writer.write(&batch)?;
        if part.writer.in_progress_size() >= GROUP_BYTES {
            part.writer.flush()?;
        }
        self.pending.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{Reference, Status};

    #[test]
    fn rotates_parts_without_losing_rows() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("data")).unwrap();
        let mut inventory = Inventory::new(root.path()).unwrap();
        let mut writer = Writer::new(root.path(), "fixture");
        for ordinal in 0..=FILE_ROWS {
            writer
                .push(
                    Row {
                        corpus_version: "fixture".into(),
                        source_id: "input".into(),
                        reference: Reference {
                            ordinal,
                            source: 0,
                            shard: 0,
                            row: ordinal,
                            record_id: ordinal.to_string(),
                            content_sha256: "hash".into(),
                            status: Status::Unverified,
                        },
                        synthetic: false,
                        text: Some("fixture".into()),
                        payload: None,
                        document_id: Some("document".into()),
                        token_count: Some(1),
                        origin: None,
                    },
                    &mut inventory,
                )
                .unwrap();
        }
        writer.finish(&mut inventory).unwrap();
        assert_eq!((inventory.files, inventory.rows), (2, FILE_ROWS + 1));
    }
}
