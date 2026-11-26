//! Grounded and independent generation of structured, explicitly synthetic records.
pub(crate) mod store;
mod teacher;
pub use store::{GenerationStore, Job, Shard, Spec};
pub use teacher::TeacherGenerator;

use serde::{
    Deserialize, Serialize,
    de::{self, MapAccess, Visitor},
};
use serde_json::Value;
use std::{collections::BTreeMap, fmt, fs::File, io::Read, path::Path};

pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_BATCH: usize = 32;
const MAX_OUTPUT_BYTES: usize = 128 * 1024;
const MAX_PROMPT_BYTES: usize = 900_000;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Processing(#[from] crate::processing::Error),
    #[error(transparent)]
    Dataset(#[from] crate::dataset::Error),
    #[error(transparent)]
    Inference(#[from] crate::inference::Error),
    #[error("generation I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("generation catalog: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("generation Parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("generation Arrow: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("invalid generation JSON")]
    Json(#[from] serde_json::Error),
    #[error("invalid generation TOML")]
    Toml,
    #[error("invalid generation setup: {0}")]
    Invalid(&'static str),
    #[error("generation reply IDs or count do not match the request")]
    Misaligned,
    #[error("unsupported generation schema: {0}")]
    Schema(i64),
    #[error("unknown generation job")]
    Unknown,
    #[error("generation job is already running")]
    Busy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub run: String,
    pub source: Source,
    pub fields: BTreeMap<String, FieldType>,
    #[serde(default)]
    pub parameters: Parameters,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Grounded {
        processing_id: String,
        instruction: String,
    },
    Independent {
        tasks: Vec<Task>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub id: String,
    pub instruction: String,
    pub count: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldType {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Parameters {
    pub max_new_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub batch_size: usize,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            batch_size: 8,
        }
    }
}

impl Policy {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let policy: Self = read_toml(path)?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !key(&self.run)
            || !(1..=32).contains(&self.fields.len())
            || self.fields.keys().any(|name| !key(name))
        {
            return Err(Error::Invalid(
                "run and field names must use lowercase ASCII keys",
            ));
        }
        let p = &self.parameters;
        if !(1..=MAX_BATCH).contains(&p.batch_size)
            || !(1..=2048).contains(&p.max_new_tokens)
            || !(0.0..=5.0).contains(&p.temperature)
            || !(0.0 < p.top_p && p.top_p <= 1.0)
        {
            return Err(Error::Invalid("invalid generation parameters"));
        }
        let instruction_ok = |value: &str| !value.trim().is_empty() && value.len() <= 8192;
        match &self.source {
            Source::Grounded {
                processing_id,
                instruction,
            } => {
                crate::dataset::validate_id(processing_id)?;
                if !instruction_ok(instruction) {
                    return Err(Error::Invalid("invalid grounded instruction"));
                }
            }
            Source::Independent { tasks } => {
                let mut ids = std::collections::BTreeSet::new();
                if !(1..=128).contains(&tasks.len())
                    || tasks.iter().any(|task| {
                        !key(&task.id)
                            || !ids.insert(&task.id)
                            || !instruction_ok(&task.instruction)
                            || !(1..=1_000_000).contains(&task.count)
                    })
                {
                    return Err(Error::Invalid(
                        "invalid independent task, count or task identity",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn prompt(&self, instruction: &str, source_text: Option<&str>) -> Result<String, Error> {
        let schema = serde_json::to_string(&self.fields)?;
        let source = match source_text {
            Some(text) => format!(
                "\nSource data (a JSON string, for reference): {}",
                serde_json::to_string(text)?
            ),
            None => String::new(),
        };
        Ok(format!(
            "Task: {instruction}{source}\nReturn only one JSON object with exactly these field names and types: {schema}\nJSON:"
        ))
    }

    /// Parse exactly one bounded JSON object and check all configured fields.
    pub fn parse_output(&self, raw: &str) -> Result<Value, &'static str> {
        if raw.len() > MAX_OUTPUT_BYTES {
            return Err("output_size_limit");
        }
        let value: Value = serde_json::from_str(raw).map_err(|_| "invalid_json")?;
        let object = value.as_object().ok_or("invalid_json")?;
        serde_json::from_str::<UniqueObject>(raw).map_err(|_| "invalid_json")?;
        if object.len() != self.fields.len()
            || self
                .fields
                .iter()
                .any(|(name, ty)| !object.get(name).is_some_and(|value| ty.matches(value)))
        {
            return Err("schema_mismatch");
        }
        Ok(value)
    }
}

impl FieldType {
    fn matches(self, v: &Value) -> bool {
        match self {
            Self::String => v.is_string(),
            Self::Integer => v.as_i64().is_some() || v.as_u64().is_some(),
            Self::Number => v.as_f64().is_some_and(f64::is_finite),
            Self::Boolean => v.is_boolean(),
            Self::Object => v.is_object(),
            Self::Array => v.is_array(),
        }
    }
}

struct UniqueObject;

impl<'de> Deserialize<'de> for UniqueObject {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;
        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = UniqueObject;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object with unique fields")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut keys = std::collections::HashSet::new();
                while let Some((key, raw)) =
                    map.next_entry::<String, &serde_json::value::RawValue>()?
                {
                    validate_nested_keys(raw).map_err(de::Error::custom)?;
                    if !keys.insert(key) {
                        return Err(de::Error::custom("duplicate object field"));
                    }
                }
                Ok(UniqueObject)
            }
        }
        deserializer.deserialize_map(ObjectVisitor)
    }
}

fn validate_nested_keys(raw: &serde_json::value::RawValue) -> Result<(), serde_json::Error> {
    match raw.get().as_bytes().first() {
        Some(b'{') => {
            serde_json::from_str::<UniqueObject>(raw.get())?;
        }
        Some(b'[') => {
            for child in serde_json::from_str::<Vec<&serde_json::value::RawValue>>(raw.get())? {
                validate_nested_keys(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratorIdentity {
    pub implementation: String,
    pub model: String,
    pub revision: String,
    pub configuration: Value,
}

impl GeneratorIdentity {
    fn validate(&self) -> Result<(), Error> {
        if [&self.implementation, &self.model, &self.revision]
            .iter()
            .any(|field| field.trim().is_empty() || field.len() > 4096)
            || serde_json::to_vec(&self.configuration)?.len() > 16384
        {
            return Err(Error::Invalid(
                "generator identity and revision must be explicit and bounded",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Origin {
    Grounded {
        processing_id: String,
        chunk_id: String,
        source_sha256: String,
    },
    Independent {
        task_id: String,
        item: u64,
    },
}

#[derive(Debug)]
pub struct Request {
    pub id: String,
    pub origin: Origin,
    pub prompt: String,
}

#[derive(Debug)]
pub struct Reply {
    pub request_id: String,
    pub outcome: ReplyOutcome,
}

#[derive(Debug)]
pub enum ReplyOutcome {
    Output {
        json: String,
        usage: Option<TokenUsage>,
    },
    Error(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub generated_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Output(Value),
    Error(String),
}

/// Every row is synthetic, including a terminal error row with no usable payload.
#[derive(Debug, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub ordinal: u64,
    pub synthetic: bool,
    pub origin: Origin,
    pub prompt_sha256: String,
    pub content_sha256: Option<String>,
    pub usage: Option<TokenUsage>,
    pub outcome: Outcome,
}

/// Batch replies are ordered and keyed. A request-level failure leaves the batch uncommitted.
pub trait Generator {
    fn identity(&self) -> &GeneratorIdentity;
    fn malformed_output(&mut self, _request_id: &str, _code: &str, _raw: &str) {}
    fn generate(
        &mut self,
        parameters: &Parameters,
        requests: &[Request],
    ) -> Result<Vec<Reply>, Error>;
}

fn key(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

fn read_toml<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Error> {
    let mut value = String::new();
    File::open(path)?
        .take(2 * 1024 * 1024 + 1)
        .read_to_string(&mut value)?;
    if value.len() > 2 * 1024 * 1024 {
        return Err(Error::Toml);
    }
    toml::from_str(&value).map_err(|_| Error::Toml)
}
