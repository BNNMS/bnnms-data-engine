use super::{
    Candidate, Catalog, Content, Error, Source, code, digest,
    input::{self, Input},
    read_toml,
};
use crate::generation;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::{ops::ControlFlow, path::Path};

const VERSION: u32 = 1;
const BUILTIN: &str = "bde_structural_v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validation {
    pub source: Source,
    #[serde(default = "enabled")]
    pub exact_duplicates: bool,
}
fn enabled() -> bool {
    true
}

impl Validation {
    pub fn load(path: &Path) -> Result<Self, Error> {
        read_toml(path)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Structural,
    IndependentEvidence,
    ModelReview,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatorSpec {
    pub id: String,
    pub revision: String,
    pub method: Method,
    pub configuration: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Pass,
    Fail,
    Uncertain,
    NotApplicable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Check {
    pub decision: Decision,
    /// Use a stable code identifying the check outcome or evidence reference.
    pub code: String,
    pub evidence: Option<String>,
}

pub trait Validator {
    fn spec(&self) -> ValidatorSpec;
    /// Implementors declaring IndependentEvidence must use evidence independent of the producer.
    /// Model-based opinions must use ModelReview, including reviews by a different model.
    fn check(&mut self, candidate: &Candidate) -> Result<Check, Error>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Verified,
    Rejected,
    Uncertain,
    Unverified,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Finding {
    pub validator: String,
    pub method: Method,
    pub check: Check,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ResultRow {
    pub record_id: String,
    pub sequence: u64,
    pub row: u64,
    pub content_sha256: Option<String>,
    pub status: Status,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VerificationSpec {
    pub schema: u32,
    pub policy: Validation,
    pub validators: Vec<ValidatorSpec>,
    pub input: super::Descriptor,
}

#[derive(Debug, Serialize)]
pub struct Verification {
    pub id: String,
    pub spec: VerificationSpec,
    pub shards: u64,
    pub next_shard: u64,
    pub rows: u64,
    pub complete: bool,
}

impl Catalog {
    pub fn verification(&self, id: &str) -> Result<Verification, Error> {
        crate::dataset::validate_id(id)?;
        let row = self
            .db
            .query_row(
                "SELECT spec,shards,next_shard,rows FROM verification WHERE id=?1",
                [id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, u64>(1)?,
                        row.get::<_, u64>(2)?,
                        row.get::<_, u64>(3)?,
                    ))
                },
            )
            .optional()?
            .ok_or(Error::Unknown)?;
        let spec: VerificationSpec = serde_json::from_str(&row.0)?;
        if spec.schema != VERSION {
            return Err(Error::Schema(spec.schema.into()));
        }
        Ok(Verification {
            id: id.into(),
            spec,
            shards: row.1,
            next_shard: row.2,
            rows: row.3,
            complete: row.1 == row.2,
        })
    }

    pub fn verify(
        &mut self,
        policy: &Validation,
        validators: &mut [&mut dyn Validator],
        mut progress: impl FnMut(&Verification) -> ControlFlow<()>,
    ) -> Result<Verification, Error> {
        let input = Input::open(&self.root, &policy.source)?;
        if validators.len() > 16 {
            return Err(Error::Invalid("too many validators"));
        }
        let mut ids = std::collections::BTreeSet::from([BUILTIN.to_owned()]);
        let mut specs = vec![ValidatorSpec {
            id: BUILTIN.into(),
            revision: "1".into(),
            method: Method::Structural,
            configuration: serde_json::json!({"exact_duplicates":policy.exact_duplicates}),
        }];
        for validator in &*validators {
            let spec = validator.spec();
            if !code(&spec.id)
                || !ids.insert(spec.id.clone())
                || spec.revision.trim().is_empty()
                || spec.revision.len() > 256
                || serde_json::to_vec(&spec.configuration)?.len() > 16384
            {
                return Err(Error::Invalid("invalid or repeated validator identity"));
            }
            specs.push(spec);
        }
        let spec = VerificationSpec {
            schema: VERSION,
            policy: policy.clone(),
            validators: specs,
            input: input.descriptor().clone(),
        };
        let encoded = serde_json::to_string(&spec)?;
        let id = digest(encoded.as_bytes());
        self.db.execute(
            "INSERT OR IGNORE INTO verification(id,spec,shards) VALUES (?1,?2,?3)",
            params![id, encoded, spec.input.shards],
        )?;
        let mut job = self.verification(&id)?;
        if progress(&job).is_break() || job.complete {
            return Ok(job);
        }
        let grounded = self.index_grounding(&input)?;
        while !job.complete {
            let tx = self
                .db
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            // Re-read after taking the writer lock, so concurrent runners cannot publish twice.
            let (seq, mut count): (u64, u64) = tx.query_row(
                "SELECT next_shard,rows FROM verification WHERE id=?1",
                [&id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            if seq == job.shards {
                job.next_shard = seq;
                job.rows = count;
                job.complete = true;
                break;
            }
            {
                let mut insert=tx.prepare_cached("INSERT INTO findings(job,sequence,row,record_id,result) VALUES (?1,?2,?3,?4,?5)")?;
                let mut seen =
                    tx.prepare_cached("INSERT OR IGNORE INTO seen(job,digest) VALUES (?1,?2)")?;
                let mut ground = tx.prepare_cached(if grounded.is_some() {
                    "SELECT chunk,digest FROM temp.ground WHERE ordinal=?1"
                } else {
                    "SELECT NULL,NULL WHERE ?1 IS NULL"
                })?;
                input.walk(seq, false, |row, ordinal, candidate| {
                    let actual = input::actual(&candidate)?.map(|value| value.0);
                    let reason = structural(
                        &input,
                        &candidate,
                        actual.as_deref(),
                        ordinal,
                        grounded.as_deref(),
                        || {
                            ground
                                .query_row([ordinal], |row| Ok((row.get(0)?, row.get(1)?)))
                                .optional()
                                .map_err(Error::from)
                        },
                    )?;
                    let check = if let Some(reason) = reason {
                        Check {
                            decision: Decision::Fail,
                            code: reason.into(),
                            evidence: None,
                        }
                    } else if policy.exact_duplicates && seen.execute(params![id, actual])? == 0 {
                        Check {
                            decision: Decision::Fail,
                            code: "exact_duplicate".into(),
                            evidence: None,
                        }
                    } else {
                        Check {
                            decision: Decision::Pass,
                            code: "structural_checks_passed".into(),
                            evidence: None,
                        }
                    };
                    let mut findings = vec![Finding {
                        validator: BUILTIN.into(),
                        method: Method::Structural,
                        check,
                    }];
                    if findings[0].check.decision == Decision::Pass {
                        for (validator, spec) in
                            validators.iter_mut().zip(&job.spec.validators[1..])
                        {
                            let check = validator.check(&candidate)?;
                            if !code(&check.code)
                                || check.evidence.as_ref().is_some_and(|value| {
                                    value.trim().is_empty() || value.len() > 2048
                                })
                            {
                                return Err(Error::Invalid("invalid validator finding code"));
                            }
                            findings.push(Finding {
                                validator: spec.id.clone(),
                                method: spec.method,
                                check,
                            });
                        }
                    }
                    let status = classify(&findings);
                    let stored = StoredFinding {
                        content_sha256: actual,
                        status,
                        findings,
                    };
                    insert.execute(params![
                        id,
                        seq,
                        row,
                        candidate.id,
                        serde_json::to_string(&stored)?
                    ])?;
                    count += 1;
                    Ok(())
                })?;
            }
            if count > job.spec.input.rows || seq + 1 == job.shards && count != job.spec.input.rows
            {
                return Err(Error::Integrity("verification input row count mismatch"));
            }
            tx.execute(
                "UPDATE verification SET next_shard=?2,rows=?3 WHERE id=?1",
                params![id, seq + 1, count],
            )?;
            tx.commit()?;
            job.next_shard = seq + 1;
            job.rows = count;
            job.complete = job.next_shard == job.shards;
            if progress(&job).is_break() {
                break;
            }
        }
        if grounded.is_some() {
            self.db.execute_batch("DROP TABLE temp.ground")?;
        }
        Ok(job)
    }

    fn index_grounding(&mut self, input: &Input) -> Result<Option<String>, Error> {
        let Some(id) = input
            .descriptor()
            .upstream
            .as_ref()
            .filter(|_| matches!(input, Input::Synthetic(..)))
        else {
            return Ok(None);
        };
        let ground = Input::open(&self.root, &Source::Chunks { id: id.clone() })?;
        let tx = self.db.transaction()?;
        tx.execute_batch("DROP TABLE IF EXISTS temp.ground; CREATE TEMP TABLE ground(ordinal INTEGER PRIMARY KEY,chunk TEXT,digest TEXT)")?;
        {
            let mut insert = tx.prepare("INSERT INTO temp.ground VALUES(?1,?2,?3)")?;
            let mut index = 0;
            for sequence in 0..ground.descriptor().shards {
                ground.walk(sequence, false, |_, _, candidate| {
                    let (hash, _) = input::actual(&candidate)?
                        .ok_or(Error::Integrity("missing grounded text"))?;
                    if candidate.declared_sha256.as_deref() != Some(&hash) {
                        return Err(Error::Integrity("grounding input content hash mismatch"));
                    }
                    insert.execute(params![index, candidate.id, hash])?;
                    index += 1;
                    Ok(())
                })?;
            }
            if index != ground.descriptor().rows {
                return Err(Error::Integrity("grounding row count mismatch"));
            }
        }
        tx.commit()?;
        Ok(Some(id.clone()))
    }

    pub fn visit_findings(
        &self,
        id: &str,
        mut visitor: impl FnMut(ResultRow) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        self.verification(id)?;
        let mut stmt = self.db.prepare(
            "SELECT record_id,sequence,row,result FROM findings WHERE job=?1 ORDER BY sequence,row",
        )?;
        let mut rows = stmt.query([id])?;
        while let Some(row) = rows.next()? {
            let result = decode_finding(row)?;
            if visitor(result)?.is_break() {
                break;
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct StoredFinding {
    content_sha256: Option<String>,
    status: Status,
    findings: Vec<Finding>,
}

fn decode_finding(row: &rusqlite::Row<'_>) -> Result<ResultRow, Error> {
    let stored: StoredFinding = serde_json::from_str(&row.get::<_, String>(3)?)?;
    Ok(ResultRow {
        record_id: row.get(0)?,
        sequence: row.get(1)?,
        row: row.get(2)?,
        content_sha256: stored.content_sha256,
        status: stored.status,
        findings: stored.findings,
    })
}

pub(super) fn finding(db: &Connection, job: &str, id: &str) -> Result<Option<ResultRow>, Error> {
    let mut statement = db.prepare_cached(
        "SELECT record_id,sequence,row,result FROM findings WHERE job=?1 AND record_id=?2",
    )?;
    let mut rows = statement.query(params![job, id])?;
    rows.next()?.map(decode_finding).transpose()
}

fn structural(
    input: &Input,
    candidate: &Candidate,
    actual: Option<&str>,
    ordinal: Option<u64>,
    grounded: Option<&str>,
    ground: impl FnOnce() -> Result<Option<(String, String)>, Error>,
) -> Result<Option<&'static str>, Error> {
    if actual.is_none() {
        return Ok(Some("generation_error"));
    }
    if candidate.declared_sha256.as_deref() != actual {
        return Ok(Some("content_hash_mismatch"));
    }
    match (&candidate.content, input) {
        (Content::Text(text), Input::Chunks(..))
            if !text.trim().is_empty() && candidate.tokens.is_some_and(|count| count > 0) =>
        {
            Ok(None)
        }
        (Content::Structured(value), Input::Synthetic(_, _, spec)) => {
            if spec
                .policy
                .parse_output(&serde_json::to_string(value)?)
                .is_err()
            {
                return Ok(Some("schema_mismatch"));
            }
            match (&spec.policy.source, &candidate.origin) {
                (
                    generation::Source::Grounded { .. },
                    Some(generation::Origin::Grounded {
                        processing_id,
                        chunk_id,
                        source_sha256,
                    }),
                ) if Some(processing_id.as_str()) == grounded => Ok((ground()?.as_ref()
                    != Some(&(chunk_id.clone(), source_sha256.clone())))
                .then_some("source_consistency_mismatch")),
                (
                    generation::Source::Independent { tasks },
                    Some(generation::Origin::Independent { task_id, item }),
                ) if independent_reference(tasks, ordinal, task_id, *item) => Ok(None),
                _ => Ok(Some("source_consistency_mismatch")),
            }
        }
        _ => Ok(Some("schema_mismatch")),
    }
}

fn classify(findings: &[Finding]) -> Status {
    let mut verified = false;
    let mut uncertain = false;
    for finding in findings {
        match (finding.method, finding.check.decision) {
            (Method::Structural, Decision::Fail) => return Status::Rejected,
            (Method::IndependentEvidence, Decision::Fail) if finding.check.evidence.is_some() => {
                return Status::Rejected;
            }
            (Method::IndependentEvidence, Decision::Fail) => uncertain = true,
            (Method::IndependentEvidence, Decision::Pass) if finding.check.evidence.is_some() => {
                verified = true
            }
            (Method::IndependentEvidence, Decision::Pass) => uncertain = true,
            (Method::ModelReview, Decision::Pass | Decision::Fail | Decision::Uncertain)
            | (_, Decision::Uncertain) => uncertain = true,
            _ => (),
        }
    }
    if uncertain {
        Status::Uncertain
    } else if verified {
        Status::Verified
    } else {
        Status::Unverified
    }
}

fn independent_reference(
    tasks: &[generation::Task],
    ordinal: Option<u64>,
    task_id: &str,
    item: u64,
) -> bool {
    let Some(mut ordinal) = ordinal else {
        return false;
    };
    for task in tasks {
        if ordinal < task.count {
            return task.id == task_id && ordinal == item;
        }
        ordinal -= task.count;
    }
    false
}
