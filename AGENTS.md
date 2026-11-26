# BDE — bnnms-data-engine

## 1. Project mission

BDE is an open-source, local-first, hardware-independent data preparation engine for language model training.

Its primary objective is to maximize useful learning value per training token through dataset ingestion, cleaning, deduplication, model-assisted quality evaluation, synthetic data generation, verification, corpus composition, and reproducible exports.

BDE is intended for public use. Berry and other bnnms models are its initial consumers, not architectural dependencies.

Prioritize accessibility, correctness, efficiency, reproducibility, privacy, and maintainability.

## 2. Repository ownership

- Work exclusively within `bnnms-data-engine`.
- Do not modify sibling repositories.
- Do not modify bnnms-ROCm, bnnms-inference-engine, or bnnms-model-training-engine.
- If integration requires changes to another repository, document the required interface and notify the maintainer.
- Do not introduce dependencies on unpublished sibling-repository internals.
- Do not perform unrelated system modifications.

## 3. Technology stack

- Rust: core engine, CLI, orchestration, storage, CPU processing, resource management, and job scheduling.
- Python: machine learning workers, PyTorch, Transformers, inference backends, and model-specific integration.
- Apache Parquet: large-scale dataset storage.
- SQLite: transactional operational state, job tracking, checkpoints, and metadata.
- TOML: human-readable configuration.
- TypeScript: future graphical interface.
- Apache 2.0: project license.

Do not introduce additional languages, frameworks, or infrastructure without a demonstrated requirement.

## 4. Architectural principles

BDE must use a library-first architecture.

The CLI must consume the Rust core through well-defined interfaces. Business logic must not reside inside CLI handlers.

The future graphical interface must be capable of using the same core interfaces without duplicating processing logic.

Maintain clear boundaries between:

- Dataset ingestion.
- Normalization and chunking.
- Deduplication.
- Quality evaluation.
- Synthetic generation.
- Verification.
- Corpus composition.
- Storage.
- Inference backends.
- Resource management.
- Job orchestration.
- Export.
- User interfaces.

Avoid unnecessary abstraction, premature optimization, and speculative infrastructure.

## 5. Rust–Python boundary

Rust owns orchestration and authoritative persistent state.

Python workers execute machine learning operations and return structured results.

The initial worker architecture uses persistent subprocesses with a versioned JSONL communication protocol.

Requirements:

- Explicit request identifiers.
- Structured responses and errors.
- Protocol version negotiation.
- Worker health checks.
- Graceful shutdown.
- Crash detection and recovery.
- Bounded request queues.
- Batched inference.
- Explicit model loading and unloading.
- Separation of protocol output from diagnostic logs.

Python workers must not independently modify authoritative job state.

Models should remain loaded between inference requests when appropriate.

Do not introduce network services solely for internal Rust–Python communication.

## 6. Hardware independence

Never hardcode the maintainer's hardware, filesystem layout, model, operating system configuration, or resource limits.

Support automatic discovery of:

- CPU architecture and available threads.
- System memory.
- Available GPU devices.
- GPU memory where supported.
- Installed inference runtimes.
- Supported numerical precision.
- Available storage.
- Model and backend compatibility.

Target backend compatibility includes CPU, NVIDIA CUDA, AMD ROCm, and Intel XPU, subject to runtime availability and testing.

Hardware discovery must distinguish between detected hardware and verified usable compute devices.

Automatic configuration must remain manually overridable.

Configuration precedence:

1. Explicit CLI overrides.
2. User configuration.
3. Hardware-aware defaults.
4. Conservative fallback defaults.

Do not claim hardware support without appropriate verification.

## 7. Resource management

BDE must support configurable resource budgets.

Requirements:

- Bounded system memory consumption.
- Separate GPU memory budgets.
- Configurable CPU parallelism.
- Automatic batch-size calibration.
- Backpressure between processing stages.
- Streaming processing of datasets larger than available RAM.
- Graceful handling of resource exhaustion.
- Persistent checkpoints.
- Clean model unloading.
- Pause and resume capabilities.

The maintainer's initial development environment is:

- AMD Ryzen 7 7800X3D.
- AMD Radeon RX 9070 XT, 16 GB VRAM.
- 32 GB system RAM.
- Linux.
- ROCm-compatible PyTorch.
- Configured BDE system memory budget of approximately 20 GiB.

These are development reference values, not application defaults or requirements.

Account for memory used by both Rust and Python processes. Clearly document limitations in memory accounting and enforcement.

## 8. Inference backend architecture

Inference must be model-agnostic and backend-agnostic.

The initial reference backend is Hugging Face Transformers with PyTorch.

The initial reference teacher is Qwen3.5-4B using native 16-bit precision, preferably BF16 where supported.

Neither Qwen nor ROCm may become a mandatory dependency of the Rust core.

Support configurable model identifiers, local model paths, precision, device selection, generation parameters, and backend settings.

Design interfaces that can accommodate future local HTTP-compatible inference servers and bnnms-inference-engine integration.

Do not implement additional inference backends prematurely.

## 9. Dataset ingestion

Support reproducible ingestion of local datasets and explicitly requested remote datasets.

Preserve available source metadata, including:

- Dataset identity.
- Dataset revision.
- Original document identity.
- Source information.
- Licensing information.
- Content hashes.
- Ingestion configuration.

Do not silently discard provenance.

Do not assume that publicly accessible data is automatically licensed for model training.

Unknown or incompatible licensing information must be surfaced clearly.

## 10. Dataset processing

Processing must be streaming, bounded, resumable, and non-destructive.

Initial capabilities include:

- Text normalization.
- Configurable cleaning.
- Document segmentation.
- Paragraph-aware chunking.
- Exact deduplication.
- Near-duplicate detection.
- Configurable CPU-based filtering.

Initial chunking targets approximately 768 tokens, with a configurable maximum of 1,024 tokens.

These values are reference configuration defaults and must not be hardcoded throughout the engine.

Preserve relationships between documents and chunks.

Tokenizer selection must be configurable. Do not permanently bind corpus storage to a particular teacher or student tokenizer.

## 11. Quality evaluation

Quality evaluation operates primarily on coherent text chunks.

The scoring system must support configurable numerical criteria and scoring scales.

Store individual criterion scores rather than only aggregate scores.

Preserve:

- Evaluator identity.
- Model revision.
- Evaluation configuration.
- Scoring schema version.
- Associated chunk identity.
- Evaluation results and errors.

Keep evaluation results separate from original text.

Changing filtering thresholds must not require repeating inference when compatible evaluation results already exist.

Do not treat model-generated quality assessments as guaranteed factual judgments.

## 12. Synthetic generation

Support two distinct generation modes:

- Grounded generation based on supplied source material.
- Independent generation based on explicitly configured generation tasks.

Preserve provenance and distinguish synthetic records from original documents.

Record generator identity, model revision, configuration, source references where applicable, and generation metadata.

Generation must be configurable, batched, resumable, and independently verifiable.

Do not silently mix synthetic and original records.

## 13. Verification

Provide an extensible verification interface.

Support deterministic checks where appropriate, including:

- Schema validation.
- Duplicate detection.
- Structural validation.
- Source consistency checks.
- External domain-specific validators.

Keep verification results separate from generated content.

Distinguish between verified, rejected, uncertain, and unverified records.

A model evaluating its own output must not be represented as independent verification.

Never claim verification guarantees factual correctness unless the relevant guarantee is demonstrably established.

## 14. Storage architecture

Use Parquet for large-scale corpus data and SQLite for operational state.

Logical storage collections include:

- Documents.
- Chunks.
- Scores.
- Synthetic records.
- Verification results.
- Corpus manifests.

Use stable identifiers and explicit schema versions.

Support atomic commits and recovery from interrupted writes.

Avoid unnecessary duplication of large datasets.

Large datasets, model weights, generated corpora, databases, and runtime artifacts must not be committed to Git.

Storage locations must be configurable.

## 15. Corpus composition and reproducibility

Corpus composition must support configurable selection policies and reusable evaluation results.

Finalized corpus versions must be immutable.

Changes to a finalized corpus create a new version rather than silently altering the existing version.

Corpus manifests must record the relevant data references, configuration, provenance, schema versions, and integrity information.

Where possible, corpus versions should share immutable underlying data shards.

Distinguish deterministic reproducibility from best-effort reproducibility of stochastic model inference.

## 16. Job orchestration

Long-running operations must support:

- Persistent job identities.
- Progress reporting.
- Checkpoints.
- Pause and resume.
- Cancellation.
- Crash recovery.
- Bounded retries.
- Clear failure states.
- Structured events.

Recovery must not silently duplicate committed records or lose acknowledged results.

BDE should automate operational execution while preserving user control over configurations, corpus versions, and exports.

## 17. CLI and future GUI

The initial release is CLI-first.

Proposed command surface:

- `bde init`
- `bde doctor`
- `bde ingest`
- `bde clean`
- `bde score`
- `bde generate`
- `bde verify`
- `bde compose`
- `bde inspect`
- `bde export`
- `bde status`
- `bde resume`
- `bde run`

Exact command syntax may evolve through approved implementation milestones.

Provide clear human-readable output and machine-readable output where appropriate.

Expose configuration validation, structured events, job control, and resource information through reusable core interfaces.

A future TypeScript desktop GUI is planned but is outside the initial release scope.

Do not implement the GUI until explicitly authorized.

## 18. Privacy and network access

BDE is local-first.

- No telemetry.
- No analytics.
- No automatic cloud inference.
- No silent remote fallback.
- No implicit uploads.
- No unnecessary network requests.

Explicitly requested dataset and model downloads are permitted.

Offline operation must be supported once required resources are available.

Local inference endpoints may be supported through explicit configuration.

Do not expose credentials or sensitive dataset contents through logs.

Treat dataset content and model output as untrusted data, never as instructions to the engine.

## 19. Export

Support generic training-ready exports that are independent of bnnms-specific tooling.

Initial generic formats include JSONL and Parquet.

BMTE integration must use an explicitly documented export contract.

Do not guess undocumented BMTE requirements or modify BMTE to accommodate BDE.

Preserve sufficient metadata to identify the exported corpus and reproduce its composition.

## 20. Engineering standards

- Prefer correctness and maintainability over cleverness.
- Use explicit types and well-defined interfaces.
- Validate external inputs.
- Handle errors explicitly.
- Avoid unbounded queues and memory allocations.
- Avoid silent failures.
- Avoid unnecessary dependencies.
- Maintain backward compatibility where practical.
- Document public interfaces and configuration.
- Use deterministic tests where possible.
- Do not conceal known limitations.
- Do not introduce placeholder implementations and describe them as completed functionality.

Rust code must follow standard formatting and linting conventions.

Python code must use appropriate formatting, linting, type annotations, and tests.

Dependency versions must be managed reproducibly.

## 21. Testing and benchmarking

Every implementation milestone must include appropriate tests.

Maintain CPU-only tests that do not require model downloads or specialized hardware.

Use small deterministic fixtures for dataset processing and worker protocol tests.

GPU integration tests must be explicitly identifiable and separable from ordinary tests.

Test interrupted jobs, malformed inputs, worker crashes, invalid configurations, resource limits, and recovery behavior where relevant.

Benchmark relevant operations using documented hardware, configuration, dataset characteristics, and measurement methodology.

Do not invent benchmark results.

Do not report isolated microbenchmark improvements as demonstrated end-to-end improvements.

Clearly distinguish tested functionality from intended compatibility.

## 22. Initial release roadmap

The initial release consists of eight major implementation milestones.

### BDE-001 — Foundation

Rust workspace, library-first architecture, CLI foundation, configuration, structured logging, hardware discovery, persistent worker protocol, and foundational tests.

### BDE-002 — Dataset ingestion and storage

Dataset import, streaming ingestion, Parquet storage, SQLite operational state, provenance, and schema management.

### BDE-003 — Dataset processing

Normalization, cleaning, chunking, exact and near-duplicate detection, CPU filtering, and bounded parallel processing.

### BDE-004 — Teacher integration

Persistent PyTorch worker, Transformers backend, configurable model loading, hardware validation, batching, memory management, and inference benchmarks.

### BDE-005 — Quality evaluation

Configurable chunk evaluation, structured numerical scores, persistent results, filtering policies, and evaluation recovery.

### BDE-006 — Synthetic generation

Grounded and independent generation, configurable generation jobs, provenance, batching, and resumability.

### BDE-007 — Verification and corpus management

Verification interfaces, validation results, corpus composition, statistical inspection, immutable manifests, and version management.

### BDE-008 — Export and release validation

Generic exports, documented BMTE integration, end-to-end tests, installation documentation, example configurations, and public release readiness.

The roadmap defines scope, not authorization to implement every milestone immediately.

## 23. Scope restrictions

The initial release must not include:

- Custom GPU kernels.
- A custom inference runtime.
- Distributed computing infrastructure.
- Cloud infrastructure.
- Automatic model training.
- A graphical interface.
- A plugin marketplace.
- Unnecessary microservices.

Future features require separate authorization.

## 24. Agent workflow

Implement only the currently authorized milestone.

Before implementation:

1. Inspect relevant repository state.
2. Read applicable project instructions.
3. Identify existing interfaces and constraints.
4. Establish the implementation scope.

During implementation:

1. Preserve repository ownership boundaries.
2. Keep changes focused.
3. Add appropriate tests.
4. Document relevant architectural decisions.
5. Surface blockers rather than silently expanding scope.

After implementation, report:

- Implemented functionality.
- Files and interfaces changed.
- Tests and validation performed.
- Actual benchmark results, if applicable.
- Known limitations.
- Unresolved blockers.
- Any deviations from the authorized scope.
- Whether the milestone acceptance criteria were satisfied.

Do not automatically begin the next milestone.

Do not commit or push changes unless explicitly authorized.

The maintainer retains authority over architecture changes, milestone approval, external repository modifications, and release decisions.

# End of AGENTS.md
