//! Chunk evaluation contracts, durable score cache and offline selection.
mod store;
mod teacher;
pub use store::{EvaluationStore, Job, Record, Spec};
pub use teacher::TeacherEvaluator;

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

pub const SCORING_SCHEMA_VERSION: u32 = 1;
pub const MAX_BATCH: usize = 32;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Processing(#[from] crate::processing::Error),
    #[error(transparent)]
    Dataset(#[from] crate::dataset::Error),
    #[error(transparent)]
    Inference(#[from] crate::inference::Error),
    #[error("evaluation I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("evaluation catalog: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("evaluation Arrow input: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("evaluation Parquet input: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("invalid evaluation configuration: {0}")]
    Invalid(&'static str),
    #[error("invalid evaluation TOML")]
    Toml,
    #[error("invalid score data encoding")]
    Json(#[from] serde_json::Error),
    #[error("unsupported evaluation catalog version: {0}")]
    Schema(i64),
    #[error("unknown evaluation job")]
    Unknown,
    #[error("evaluation job is already running")]
    Busy,
    #[error("evaluator did not return one ordered result per chunk")]
    Misaligned,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Label {
    pub text: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    pub id: String,
    pub instruction: String,
    pub labels: Vec<Label>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub criteria: Vec<Criterion>,
}

impl Policy {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let policy: Self = read_toml(path)?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !(1..=16).contains(&self.criteria.len()) {
            return Err(Error::Invalid("expected 1 to 16 criteria"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for criterion in &self.criteria {
            if !key(&criterion.id)
                || !ids.insert(&criterion.id)
                || criterion.instruction.trim().is_empty()
                || criterion.instruction.len() > 4096
                || !(2..=16).contains(&criterion.labels.len())
            {
                return Err(Error::Invalid("invalid or repeated criterion"));
            }
            let mut labels = std::collections::BTreeSet::new();
            if criterion.labels.iter().any(|label| {
                !label.value.is_finite()
                    || label.text.trim().is_empty()
                    || label.text.len() > 32
                    || label.text.chars().any(char::is_control)
                    || !labels.insert(&label.text)
            }) || criterion
                .labels
                .windows(2)
                .any(|pair| pair[0].value >= pair[1].value)
            {
                return Err(Error::Invalid(
                    "label values must be finite and strictly increasing with unique text",
                ));
            }
        }
        Ok(())
    }

    fn criterion(&self, id: &str) -> Option<&Criterion> {
        self.criteria.iter().find(|value| value.id == id)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluatorIdentity {
    pub implementation: String,
    pub model: String,
    pub revision: String,
    pub configuration: serde_json::Value,
}

impl EvaluatorIdentity {
    fn validate(&self) -> Result<(), Error> {
        if [&self.implementation, &self.model, &self.revision]
            .iter()
            .any(|field| field.trim().is_empty() || field.len() > 4096)
            || serde_json::to_vec(&self.configuration)?.len() > 16384
        {
            return Err(Error::Invalid(
                "evaluator identity and revision must be explicit and bounded",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Chunk<'a> {
    pub id: &'a str,
    pub text: &'a str,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    pub criterion: String,
    pub value: f64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Scores(Vec<Score>),
    Error(String),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultRow {
    pub chunk_id: String,
    pub outcome: Outcome,
}

impl ResultRow {
    /// Decode a bounded structured reply, then validate criterion coverage at commit.
    pub fn parse_json(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > 16384 {
            return Err(Error::Invalid("score reply exceeds frame limit"));
        }
        Ok(serde_json::from_slice(bytes)?)
    }
}

pub trait Evaluator {
    fn identity(&self) -> &EvaluatorIdentity;
    /// Return terminal row errors as outcomes. A request error leaves the entire batch resumable.
    fn evaluate(&mut self, policy: &Policy, chunks: &[Chunk<'_>]) -> Result<Vec<ResultRow>, Error>;
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    #[serde(default)]
    pub minimums: BTreeMap<String, f64>,
}

impl Selection {
    pub fn load(path: &Path) -> Result<Self, Error> {
        read_toml(path)
    }

    pub(crate) fn validate(&self, policy: &Policy) -> Result<(), Error> {
        if self
            .minimums
            .iter()
            .any(|(id, value)| !value.is_finite() || policy.criterion(id).is_none())
        {
            return Err(Error::Invalid(
                "selection must reference known criteria and finite thresholds",
            ));
        }
        Ok(())
    }
}

pub(crate) fn read_toml<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Error> {
    let mut value = String::new();
    File::open(path)?.take(65537).read_to_string(&mut value)?;
    if value.len() > 65536 {
        return Err(Error::Toml);
    }
    toml::from_str(&value).map_err(|_| Error::Toml)
}

fn key(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

fn normalize(policy: &Policy, outcome: Outcome) -> Outcome {
    let Outcome::Scores(scores) = outcome else {
        return match outcome {
            Outcome::Error(code) if key(&code) => Outcome::Error(code),
            _ => Outcome::Error("invalid_result".into()),
        };
    };
    let mut seen = std::collections::BTreeSet::new();
    if scores.len() != policy.criteria.len()
        || scores.iter().any(|score| {
            let Some(criterion) = policy.criterion(&score.criterion) else {
                return true;
            };
            !seen.insert(&score.criterion)
                || !score.value.is_finite()
                || score.value < criterion.labels[0].value
                || score.value > criterion.labels[criterion.labels.len() - 1].value
        })
    {
        Outcome::Error("invalid_result".into())
    } else {
        Outcome::Scores(scores)
    }
}
