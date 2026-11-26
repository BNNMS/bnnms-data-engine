use super::{
    Catalog, Error, Source, Status, code, digest,
    input::{self, Descriptor, Input},
    read_toml, verify,
};
use crate::{
    dataset::LicenseStatus,
    evaluation::{self, EvaluationStore, Selection},
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, ops::ControlFlow, path::Path};

const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusPlan {
    pub name: String,
    pub parent: Option<String>,
    #[serde(default)]
    pub require_declared_license: bool,
    pub sources: Vec<CorpusSource>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusSource {
    pub source: Source,
    pub verification: Option<String>,
    pub evaluation: Option<String>,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default = "allowed")]
    pub allowed_statuses: Vec<Status>,
}

fn allowed() -> Vec<Status> {
    vec![Status::Verified, Status::Unverified]
}

impl CorpusPlan {
    pub fn load(path: &Path) -> Result<Self, Error> {
        read_toml(path)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceProvenance {
    pub input: Descriptor,
    pub import: Option<super::ImportProvenance>,
    pub generator: Option<crate::generation::GeneratorIdentity>,
    pub evaluation_schema: Option<u32>,
    pub verification_schema: Option<u32>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Statistics {
    pub considered: u64,
    pub selected: u64,
    pub original: u64,
    pub synthetic: u64,
    pub excluded: u64,
    pub payload_bytes: u64,
    pub min_payload_bytes: Option<u64>,
    pub max_payload_bytes: Option<u64>,
    pub known_original_tokens: u64,
    pub by_status: BTreeMap<Status, u64>,
}

#[derive(Debug, Serialize)]
pub struct Composition {
    pub id: String,
    pub plan: CorpusPlan,
    pub provenance: Vec<SourceProvenance>,
    pub statistics: Statistics,
    pub next_source: usize,
    pub next_shard: u64,
    pub version: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub version: String,
    pub plan: CorpusPlan,
    pub sources: Vec<SourceProvenance>,
    pub statistics: Statistics,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Reference {
    pub ordinal: u64,
    pub source: usize,
    pub shard: u64,
    pub row: u64,
    pub record_id: String,
    pub content_sha256: String,
    pub status: Status,
}

#[derive(Debug, Serialize)]
pub struct ShardReference {
    pub source: usize,
    pub shard: u64,
    pub sha256: String,
}

type Resolved = (Input, SourceProvenance);

impl Catalog {
    pub fn composition(&self, id: &str) -> Result<Composition, Error> {
        crate::dataset::validate_id(id)?;
        let row=self.db.query_row("SELECT plan,descriptors,stats,next_source,next_shard,version FROM builds WHERE id=?1",[id],
            |row|Ok((row.get::<_,String>(0)?,row.get::<_,String>(1)?,row.get::<_,String>(2)?,
                row.get(3)?,row.get(4)?,row.get(5)?))).optional()?.ok_or(Error::Unknown)?;
        Ok(Composition {
            id: id.into(),
            plan: serde_json::from_str(&row.0)?,
            provenance: serde_json::from_str(&row.1)?,
            statistics: serde_json::from_str(&row.2)?,
            next_source: row.3,
            next_shard: row.4,
            version: row.5,
        })
    }

    /// Build a deterministic reference manifest. A callback can pause between durable source shards.
    pub fn compose(
        &mut self,
        plan: &CorpusPlan,
        mut progress: impl FnMut(&Composition) -> ControlFlow<()>,
    ) -> Result<Composition, Error> {
        if !code(&plan.name) || !(1..=64).contains(&plan.sources.len()) {
            return Err(Error::Invalid("invalid corpus name or source count"));
        }
        if let Some(parent) = &plan.parent
            && self.manifest(parent)?.plan.name != plan.name
        {
            return Err(Error::Invalid("parent belongs to a different corpus"));
        }
        let evaluation = plan
            .sources
            .iter()
            .any(|source| source.evaluation.is_some())
            .then(|| EvaluationStore::open_read_only(&self.root))
            .transpose()?;
        let inputs = self.resolve(plan, evaluation.as_ref())?;
        let descriptors: Vec<_> = inputs.iter().map(|value| &value.1).collect();
        let plan_json = serde_json::to_string(plan)?;
        let encoded = serde_json::to_string(&descriptors)?;
        let id = digest(&serde_json::to_vec(&(VERSION, plan, &descriptors))?);
        self.db.execute(
            "INSERT OR IGNORE INTO builds(id,plan,descriptors,stats) VALUES (?1,?2,?3,?4)",
            params![
                id,
                plan_json,
                encoded,
                serde_json::to_string(&Statistics::default())?
            ],
        )?;
        let mut build = self.composition(&id)?;
        if progress(&build).is_break() || build.version.is_some() {
            return Ok(build);
        }
        loop {
            let tx = self
                .db
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            let (source, sequence, current, version): (usize, u64, String, Option<String>) = tx
                .query_row(
                    "SELECT next_source,next_shard,stats,version FROM builds WHERE id=?1",
                    [&id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )?;
            let mut stats: Statistics = serde_json::from_str(&current)?;
            if let Some(version) = version {
                build.version = Some(version);
                build.next_source = source;
                build.next_shard = sequence;
                build.statistics = stats;
                break;
            }
            let Some((input, info)) = inputs.get(source) else {
                let expected: u64 = inputs.iter().map(|(_, info)| info.input.rows).sum();
                if stats.considered != expected {
                    return Err(Error::Integrity("composition source row count mismatch"));
                }
                let version = manifest_hash(&tx, &id, plan, &descriptors, &stats)?;
                tx.execute(
                    "UPDATE builds SET version=?2 WHERE id=?1",
                    params![id, version],
                )?;
                tx.commit()?;
                build.version = Some(version);
                build.statistics = stats;
                build.next_source = source;
                build.next_shard = sequence;
                let _ = progress(&build);
                break;
            };
            let next = if sequence == info.input.shards {
                (source + 1, 0)
            } else {
                let rule = &plan.sources[source];
                let mut insert = tx.prepare_cached(
                    "INSERT INTO refs(build,ordinal,source,shard,row,record_id,digest,status)
                     VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
                )?;
                let file = input
                    .walk(sequence, true, |row, _, candidate| {
                        stats.considered += 1;
                        let Some((hash, bytes)) = input::actual(&candidate)? else {
                            stats.excluded += 1;
                            return Ok(());
                        };
                        let status = if let Some(job) = &rule.verification {
                            let result = verify::finding(&tx, job, &candidate.id)?.ok_or(
                                Error::Integrity("missing committed verification finding"),
                            )?;
                            if result.sequence != sequence
                                || result.row != row
                                || result.content_sha256.as_deref() != Some(&hash)
                            {
                                return Err(Error::Integrity(
                                    "verification finding is incompatible with source bytes",
                                ));
                            }
                            result.status
                        } else {
                            Status::Unverified
                        };
                        if !rule.allowed_statuses.contains(&status)
                            || status == Status::Rejected
                            || !score_matches(evaluation.as_ref(), rule, &candidate.id)?
                        {
                            stats.excluded += 1;
                            return Ok(());
                        }
                        if candidate.declared_sha256.as_deref() != Some(&hash) {
                            return Err(Error::Integrity("selected record content hash mismatch"));
                        }
                        insert.execute(params![
                            id,
                            stats.selected,
                            source,
                            sequence,
                            row,
                            candidate.id,
                            hash,
                            serde_json::to_string(&status)?
                        ])?;
                        stats.selected += 1;
                        if matches!(rule.source, Source::Synthetic { .. }) {
                            stats.synthetic += 1;
                        } else {
                            stats.original += 1;
                        }
                        let bytes = bytes as u64;
                        stats.payload_bytes += bytes;
                        stats.min_payload_bytes = Some(
                            stats
                                .min_payload_bytes
                                .map_or(bytes, |value| value.min(bytes)),
                        );
                        stats.max_payload_bytes = Some(
                            stats
                                .max_payload_bytes
                                .map_or(bytes, |value| value.max(bytes)),
                        );
                        stats.known_original_tokens += candidate.tokens.unwrap_or(0);
                        *stats.by_status.entry(status).or_default() += 1;
                        Ok(())
                    })?
                    .ok_or(Error::Integrity("missing shard checksum"))?;
                drop(insert);
                tx.execute(
                    "INSERT INTO files(build,source,shard,digest) VALUES(?1,?2,?3,?4)",
                    params![id, source, sequence, file],
                )?;
                (source, sequence + 1)
            };
            tx.execute(
                "UPDATE builds SET next_source=?2,next_shard=?3,stats=?4 WHERE id=?1",
                params![id, next.0, next.1, serde_json::to_string(&stats)?],
            )?;
            tx.commit()?;
            build.next_source = next.0;
            build.next_shard = next.1;
            build.statistics = stats;
            if progress(&build).is_break() {
                break;
            }
        }
        Ok(build)
    }

    fn resolve(
        &self,
        plan: &CorpusPlan,
        evaluation: Option<&EvaluationStore>,
    ) -> Result<Vec<Resolved>, Error> {
        let mut ids = std::collections::BTreeSet::new();
        plan.sources
            .iter()
            .map(|rule| {
                if !ids.insert(rule.source.id())
                    || rule.allowed_statuses.is_empty()
                    || rule.allowed_statuses.contains(&Status::Rejected)
                {
                    return Err(Error::Invalid(
                        "duplicate source or invalid allowed statuses",
                    ));
                }
                let input = Input::open(&self.root, &rule.source)?;
                let info = input.descriptor().clone();
                let verification_schema = if let Some(id) = &rule.verification {
                    let job = self.verification(id)?;
                    if !job.complete || job.spec.input != info {
                        return Err(Error::Invalid(
                            "verification must be complete and bound to the source",
                        ));
                    }
                    Some(job.spec.schema)
                } else {
                    None
                };
                let evaluation_schema = if let Some(id) = &rule.evaluation {
                    let store =
                        evaluation.ok_or(Error::Invalid("evaluation catalog unavailable"))?;
                    let job = store.inspect(id)?;
                    if !job.complete
                        || !matches!(&rule.source,Source::Chunks{id} if id==&job.processing_id)
                    {
                        return Err(Error::Invalid(
                            "evaluation must be complete and bound to the chunk source",
                        ));
                    }
                    rule.selection.validate(&job.spec.policy)?;
                    Some(job.schema)
                } else {
                    if !rule.selection.minimums.is_empty() {
                        return Err(Error::Invalid("thresholds require a stored evaluation"));
                    }
                    None
                };
                let import = match &rule.source {
                    Source::Chunks { .. } => Some(input::import_provenance(&self.root, &info)?),
                    Source::Synthetic { .. } => info
                        .upstream
                        .as_ref()
                        .map(|id| {
                            let source =
                                Input::open(&self.root, &Source::Chunks { id: id.clone() })?;
                            input::import_provenance(&self.root, source.descriptor())
                        })
                        .transpose()?,
                };
                let license = import.as_ref().map(|value| value.license_status);
                let generator = match &input {
                    Input::Synthetic(_, _, spec) => Some(spec.generator.clone()),
                    _ => None,
                };
                if matches!(license, Some(LicenseStatus::Incompatible))
                    || plan.require_declared_license
                        && !matches!(license, Some(LicenseStatus::Declared))
                {
                    return Err(Error::Invalid(
                        "source license does not satisfy the corpus plan",
                    ));
                }
                Ok((
                    input,
                    SourceProvenance {
                        input: info,
                        import,
                        generator,
                        verification_schema,
                        evaluation_schema,
                    },
                ))
            })
            .collect()
    }

    fn version_build(&self, version: &str) -> Result<String, Error> {
        crate::dataset::validate_id(version)?;
        self.db
            .query_row("SELECT id FROM builds WHERE version=?1", [version], |row| {
                row.get(0)
            })
            .optional()?
            .ok_or(Error::Unknown)
    }

    pub fn manifest(&self, version: &str) -> Result<Manifest, Error> {
        let build = self.composition(&self.version_build(version)?)?;
        Ok(Manifest {
            schema: VERSION,
            version: version.into(),
            plan: build.plan,
            sources: build.provenance,
            statistics: build.statistics,
        })
    }

    pub fn visit_versions(
        &self,
        name: &str,
        mut visitor: impl FnMut(Manifest) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        if !code(name) {
            return Err(Error::Invalid("invalid corpus name"));
        }
        let mut stmt=self.db.prepare("SELECT version FROM builds WHERE version IS NOT NULL AND json_extract(plan,'$.name')=?1 ORDER BY version")?;
        let mut rows = stmt.query([name])?;
        while let Some(row) = rows.next()? {
            let version: String = row.get(0)?;
            if visitor(self.manifest(&version)?)?.is_break() {
                break;
            }
        }
        Ok(())
    }

    pub fn visit_references(
        &self,
        version: &str,
        visitor: impl FnMut(Reference) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        references(&self.db, &self.version_build(version)?, visitor)
    }

    pub fn visit_shards(
        &self,
        version: &str,
        visitor: impl FnMut(ShardReference) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        files(&self.db, &self.version_build(version)?, visitor)
    }

    /// Resolve a pinned source shard in the current data directory without copying it.
    pub fn referenced_path(
        &self,
        version: &str,
        source: usize,
        shard: u64,
    ) -> Result<std::path::PathBuf, Error> {
        let id = self.version_build(version)?;
        let exists = self
            .db
            .query_row(
                "SELECT 1 FROM files WHERE build=?1 AND source=?2 AND shard=?3",
                params![id, source, shard],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        if !exists {
            return Err(Error::Unknown);
        }
        let manifest = self.manifest(version)?;
        let expected = manifest
            .sources
            .get(source)
            .ok_or(Error::Integrity("invalid source index"))?;
        let input = Input::open(&self.root, &expected.input.source)?;
        if input.descriptor() != &expected.input {
            return Err(Error::Integrity("source descriptor changed"));
        }
        Ok(input.path(shard)?.0)
    }

    fn audited_inputs(&self, version: &str) -> Result<(String, Manifest, Vec<Input>), Error> {
        let id = self.version_build(version)?;
        let manifest = self.manifest(version)?;
        let descriptors: Vec<_> = manifest.sources.iter().collect();
        if manifest_hash(
            &self.db,
            &id,
            &manifest.plan,
            &descriptors,
            &manifest.statistics,
        )? != version
        {
            return Err(Error::Integrity("manifest digest mismatch"));
        }
        let inputs = manifest
            .sources
            .iter()
            .map(|source| Input::open(&self.root, &source.input.source))
            .collect::<Result<Vec<_>, _>>()?;
        if inputs
            .iter()
            .zip(&manifest.sources)
            .any(|(input, source)| input.descriptor() != &source.input)
        {
            return Err(Error::Integrity("source descriptor changed"));
        }
        Ok((id, manifest, inputs))
    }

    /// Recompute the canonical manifest digest and every referenced source file digest.
    pub fn audit(&self, version: &str) -> Result<Manifest, Error> {
        let (id, manifest, inputs) = self.audited_inputs(version)?;
        files(&self.db, &id, |entry| {
            let input = inputs
                .get(entry.source)
                .ok_or(Error::Integrity("invalid source index"))?;
            let (path, _) = input.path(entry.shard)?;
            if input::file_digest(&mut File::open(path)?)? != entry.sha256 {
                return Err(Error::Integrity("referenced shard digest mismatch"));
            }
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(manifest)
    }

    /// Stream selected corpus members in manifest order and check all pinned source hashes.
    /// Treat emitted rows as provisional until this returns successfully.
    pub fn visit_members(
        &self,
        version: &str,
        mut visit: impl FnMut(Reference, super::Candidate) -> Result<(), Error>,
    ) -> Result<Manifest, Error> {
        let (id, manifest, inputs) = self.audited_inputs(version)?;
        let mut statement = self.db.prepare(
            "SELECT ordinal,source,shard,row,record_id,digest,status FROM refs WHERE build=?1 ORDER BY ordinal",
        )?;
        let mut rows = statement.query([&id])?;
        let mut next = rows.next()?.map(read_reference).transpose()?;
        let mut ordinal = 0;
        files(&self.db, &id, |entry| {
            let key = (entry.source, entry.shard);
            let input = inputs
                .get(entry.source)
                .ok_or(Error::Integrity("invalid source index"))?;
            if next
                .as_ref()
                .is_some_and(|reference| (reference.source, reference.shard) < key)
            {
                return Err(Error::Integrity("missing referenced source shard"));
            }
            let hash = if next
                .as_ref()
                .is_some_and(|reference| (reference.source, reference.shard) == key)
            {
                input
                    .walk(entry.shard, true, |row, _, candidate| {
                        if next.as_ref().is_some_and(|reference| {
                            (reference.source, reference.shard, reference.row)
                                == (key.0, key.1, row)
                        }) {
                            let reference = next.take().expect("checked reference");
                            if reference.ordinal != ordinal
                                || reference.record_id != candidate.id
                                || candidate.declared_sha256.as_deref()
                                    != Some(&reference.content_sha256)
                                || input::actual(&candidate)?
                                    .as_ref()
                                    .map(|value| value.0.as_str())
                                    != Some(&reference.content_sha256)
                            {
                                return Err(Error::Integrity(
                                    "member payload or identity mismatch",
                                ));
                            }
                            visit(reference, candidate)?;
                            ordinal += 1;
                            next = rows.next()?.map(read_reference).transpose()?;
                        }
                        Ok(())
                    })?
                    .ok_or(Error::Integrity("missing shard checksum"))?
            } else {
                let (path, _) = input.path(entry.shard)?;
                input::file_digest(&mut File::open(path)?)?
            };
            if hash != entry.sha256 {
                return Err(Error::Integrity("referenced shard digest mismatch"));
            }
            if next
                .as_ref()
                .is_some_and(|reference| (reference.source, reference.shard) == key)
            {
                return Err(Error::Integrity("missing referenced source row"));
            }
            Ok(ControlFlow::Continue(()))
        })?;
        if next.is_some() || ordinal != manifest.statistics.selected {
            return Err(Error::Integrity("manifest member count mismatch"));
        }
        Ok(manifest)
    }
}

fn score_matches(
    store: Option<&EvaluationStore>,
    rule: &CorpusSource,
    chunk: &str,
) -> Result<bool, Error> {
    let Some(job) = &rule.evaluation else {
        return Ok(true);
    };
    let store = store.ok_or(Error::Invalid("evaluation catalog unavailable"))?;
    let record = store
        .record(job, chunk)?
        .ok_or(Error::Integrity("missing stored evaluation record"))?;
    Ok(match record.outcome {
        evaluation::Outcome::Scores(scores) => scores.iter().all(|score| {
            rule.selection
                .minimums
                .get(&score.criterion)
                .is_none_or(|minimum| score.value >= *minimum)
        }),
        evaluation::Outcome::Error(_) => false,
    })
}

fn manifest_hash(
    db: &Connection,
    id: &str,
    plan: &CorpusPlan,
    descriptors: &[&SourceProvenance],
    stats: &Statistics,
) -> Result<String, Error> {
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(VERSION, plan, descriptors, stats))?);
    hash.update(b"\nfiles\n");
    files(db, id, |file| {
        hash.update(serde_json::to_vec(&file)?);
        hash.update(b"\n");
        Ok(ControlFlow::Continue(()))
    })?;
    hash.update(b"\nrecords\n");
    references(db, id, |record| {
        hash.update(serde_json::to_vec(&record)?);
        hash.update(b"\n");
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(format!("{:x}", hash.finalize()))
}

fn files(
    db: &Connection,
    id: &str,
    mut visit: impl FnMut(ShardReference) -> Result<ControlFlow<()>, Error>,
) -> Result<(), Error> {
    let mut stmt =
        db.prepare("SELECT source,shard,digest FROM files WHERE build=?1 ORDER BY source,shard")?;
    let mut rows = stmt.query([id])?;
    while let Some(row) = rows.next()? {
        if visit(ShardReference {
            source: row.get(0)?,
            shard: row.get(1)?,
            sha256: row.get(2)?,
        })?
        .is_break()
        {
            break;
        }
    }
    Ok(())
}

fn references(
    db: &Connection,
    id: &str,
    mut visit: impl FnMut(Reference) -> Result<ControlFlow<()>, Error>,
) -> Result<(), Error> {
    let mut stmt=db.prepare("SELECT ordinal,source,shard,row,record_id,digest,status FROM refs WHERE build=?1 ORDER BY ordinal")?;
    let mut rows = stmt.query([id])?;
    while let Some(row) = rows.next()? {
        if visit(read_reference(row)?)?.is_break() {
            break;
        }
    }
    Ok(())
}

fn read_reference(row: &rusqlite::Row<'_>) -> Result<Reference, Error> {
    Ok(Reference {
        ordinal: row.get(0)?,
        source: row.get(1)?,
        shard: row.get(2)?,
        row: row.get(3)?,
        record_id: row.get(4)?,
        content_sha256: row.get(5)?,
        status: serde_json::from_str(&row.get::<_, String>(6)?)?,
    })
}
