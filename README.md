# Bnnms Data Engine

Bnnms Data Engine (BDE) is a standalone, local-first CLI and Rust library for preparing language-model training data. It helps dataset maintainers and ML developers turn source documents into versioned, auditable corpora. The core runs on CPU, and optional scoring and generation use a local Python inference worker. Berry was an initial consumer. BDE accepts generic JSONL and exports JSONL or Parquet for use with other training tools.

## Install on Linux

From the source checkout, use Rust 1.95 or newer and a C toolchain:

```sh
cargo install --locked --path crates/bde-cli
bde --version
bde --help
```

The installed CLI should report `bde 0.1.2`. Python is required for `doctor`'s worker checks and for model-backed scoring and generation. The other pipeline stages can run with the Rust binary alone.

## Quickstart

Run from the source checkout. This creates an isolated synthetic input and stores the results under the ignored `target/` directory. The import output includes the ID to use for inspection, resume, or cleaning.

```sh
mkdir -p target/bde-quickstart
printf '%s\n' '{"id":"trail","text":"The trail crosses a shallow stream."}' \
  > target/bde-quickstart/documents.jsonl
bde ingest --local target/bde-quickstart/documents.jsonl --dataset quickstart \
  --data-dir target/bde-quickstart/store --json
```

For a reproducible run through every stage, follow the [offline CPU quickstart](#offline-cpu-quickstart). Use the stage examples below to run each command on your own data. Keep `--data-dir` consistent across commands when overriding the default, and replace uppercase IDs and example policy paths with your own values.

| Stage | CLI | Result |
| --- | --- | --- |
| Ingest | `ingest`, `resume` | Checkpointed local or checksum-pinned remote JSONL import with provenance |
| Process | `clean` | Normalized, filtered, deduplicated, tokenizer-aware chunks |
| Evaluate | `score`, `select` | Optional model scores and reusable threshold selection |
| Generate | `generate` | Optional grounded or independent synthetic records with lineage |
| Verify and compose | `verify`, `compose`, `versions`, `audit`, `inspect` | Validation findings and immutable corpus versions that reference stored shards |
| Export | `export`, `check-export` | JSONL or Parquet bundles with offline integrity checks |

## Configuration and diagnostics

```sh
bde init
bde config --json
bde doctor --json
```

`init` creates a starter `bde.toml` and refuses to replace an existing file. Pass `--config PATH` after the command to select another file. Without an explicit path, a missing `bde.toml` is equivalent to an empty file. An explicitly requested file must exist for `config` and `doctor`.

Configuration resolves CLI overrides first, then TOML values, then defaults. CPU parallelism defaults to the available logical thread count, with one thread as fallback. TOML data paths are relative to the configuration file. CLI data paths and relative Python executable paths are relative to the process working directory. The default data directory is `.bde`. Foundation commands use it for storage discovery and do not create it.

`doctor` reports host inventory and checks worker startup, health, capabilities, and shutdown. It returns a failure exit status if the worker check fails and still emits host inventory. Command results go to stdout. Structured diagnostics go to stderr as JSON lines with `level`, `event`, and `message` fields.

## Core interfaces

`bde-core` exposes `config::load`, `hardware::discover`, `doctor`, and `worker::Worker`. The CLI handles arguments, output, and exit status. Other frontends can call the same core APIs. Worker and diagnostic calls are synchronous, so a GUI should invoke them off its UI thread.

Host diagnostics report CPU architecture, available threads, system memory, and available space on the discovered mount containing the data directory or its nearest existing ancestor. Linux GPU inventory uses PCI sysfs and reports dedicated memory where the driver exposes it. Unsupported or unavailable measurements are represented as unknown. Python checks whether PyTorch and Transformers are discoverable without importing them. A discoverable package or device is inventory evidence. The optional inference backend verifies compute and precision with runtime probes. Host memory measurements do not enforce budgets.

## Worker protocol v1

Rust starts an isolated Python subprocess with an embedded script and optional inference dependencies. Stdout carries one UTF-8 JSON object per line. The supervisor discards worker stderr and reports structured lifecycle failures without forwarding raw worker output.

- Requests contain a positive integer `id`, integer `version`, string `method`, and object `params`.
- The first request is `hello` with `params.versions` listing the supported protocol versions. Success returns the selected version in `result.version`.
- Responses echo the request ID and selected protocol version, with exactly one of `result` or an `error` object containing a stable `code`.
- The worker supports `health`, `capabilities`, and `shutdown` after negotiation. The optional backend adds `infer_devices`, `infer_load`, `infer_generate`, `infer_memory`, and `infer_unload` within protocol v1.
- Frames are limited to 1 MiB including the newline. Each session permits one outstanding request. The deadline covers exchange I/O and response arrival. Shutdown also waits for process exit within its deadline.
- Transport failure, malformed response, mismatched IDs, and timeouts invalidate the session. The supervisor kills and reaps the child and renegotiates on the next call. The caller decides whether an interrupted operation can be retried. A valid application error leaves the session available.

The foundation health and capability requests run with the standard library. PyTorch and Transformers load lazily when inference operations require them.

## Dataset ingestion

```sh
bde ingest --local documents.jsonl --dataset example --revision v1 --license CC-BY-4.0
bde ingest --remote https://example.org/documents.jsonl --sha256 SOURCE_SHA256 --dataset example --max-remote-bytes 1073741824
bde inspect --id IMPORT_ID --json
bde resume --id IMPORT_ID
```

Use a dedicated `data_dir` for BDE storage. Inputs are UTF-8 JSONL with one object per line, a required string `text`, and an optional string, number, or null `id`. A final newline is optional. Every other field is preserved as source metadata JSON alongside the parsed text. Records over 1 MiB, blank lines, and invalid records stop the import at the previous committed shard. Inspect reports the failing record and byte offset when a record fails validation. To correct the input, ingest the corrected file as a new import.

Set the source dataset name explicitly and supply a revision and license when known. An omitted license is reported as unknown. Use `--incompatible-license` to record a known incompatibility. An explicit license is a declaration from the source. Per-record source metadata is preserved and available for downstream policy checks.

Remote input requires a direct HTTP(S) URL without credentials, query strings, or fragments and an expected SHA-256 of the staged JSONL bytes. The downloader follows zero redirects. Use the final URL for redirected files. Staging streams to disk, verifies the checksum, and defaults to at most 16 GiB per new remote response. Use `--max-remote-bytes` or `Store::stage_with_remote_limit` to lower that ceiling. A zero limit allows only already-cataloged imports and performs no network request. The limit applies to the bytes passed to the snapshot writer, including responses without a Content-Length header. An over-limit response drops the temporary snapshot and leaves the catalog unchanged. A failed initial download restarts from the beginning. Cached imports and local files do not use the remote limit. Once staging succeeds, resume works offline. Keep local input unchanged during staging to obtain a coherent snapshot.

BDE allows one new remote download at a time per data directory, across processes. A competing request fails with a busy error and can be retried. The download and retained cataloged snapshots share a 16 GiB logical-byte budget for remote admission. Resume retained imports to free space. Remote admission also removes abandoned remote staging files and snapshots left behind before their catalog commit. Local imports are independently staged and can consume disk outside this budget, although their cataloged snapshots reduce space available to the next remote request. The limit applies per data directory and does not reserve filesystem space or cover Parquet outputs, external writers, or other data roots.

### Storage and recovery

The catalog uses SQLite with bundled SQLite for consistent builds. A C toolchain is needed to build the native dependencies. Apache Arrow writes Zstandard-compressed Parquet shards under `data_dir/IMPORT_ID`. The catalog and document schema are versioned separately. Unsupported versions fail explicitly. The import identity incorporates the source snapshot SHA-256 and ingestion specification. Each document carries a stable import-scoped ID, original ID, one-based source row, text SHA-256, and source metadata. The catalog retains dataset identity, revision, source location, checksum, and license status.

An import has a durable byte offset and committed row and shard counts. Each shard contains at most 4,096 rows and targets 8 MiB of input. A final record can take a shard up to 9 MiB of input. Limits apply to input and batch sizing. RSS also includes parsing, Arrow, Parquet compression, allocation overhead, and the SQLite cache.

A writer holds an SQLite transaction while writing each shard. It syncs the Parquet file and publishes it under its final name before committing the shard entry and checkpoint together. A restart can rewrite an uncommitted shard at the same sequence. Readers consult the catalog. Direct directory globbing can encounter an uncommitted file. Completed imports are idempotent. Concurrent writers serialize through SQLite, including writers for different imports.

The CLI prints a stable import ID as soon as a snapshot is catalogued and emits checkpoint events on stderr. Interrupt the process and use `resume` with that ID. Each ingestion or resume invocation verifies the staged size and SHA-256 before parsing and keeps the same open file across checkpoints. During verification it records SHA-256 digests for 256 KiB blocks in an anonymous temporary file. The parser receives bytes only from blocks verified in memory against that index, so an in-place edit cannot publish changed bytes as part of the original snapshot. An integrity failure leaves prior committed shards intact. This adds one streaming read, a second hash over the parsed bytes, and 128 KiB of temporary digest data per GiB verified. The guarantee assumes a trusted catalog, BDE process, and data-directory parent. It does not defend against an account that can rewrite the catalog or control the BDE process, and it does not promise to detect edits to bytes already verified and consumed. The source snapshot requires temporary disk space approximately equal to the input size and is removed on successful completion when possible. An interrupted uncataloged download must restage. The next new remote request reclaims its staging file. Directory sync is implemented on Unix. Validation covered Linux process interruption and injected catalog rollback. Power-loss recovery and other operating systems were outside that validation.

Other frontends use `dataset::Store` and its `stage`, `resume`, `inspect`, and `shard` methods. The `resume` progress callback can pause between commits. Use `open_read_only` for inspection. Enumerate the committed shard sequences from zero, then open each returned path with a Parquet reader. Use the import ID to join documents to their dataset provenance.

## Dataset processing

```sh
bde clean --id IMPORT_ID --cpu-threads 4 --json
bde clean --id IMPORT_ID --policy processing.toml --tokenizer tokenizer.json --json
bde inspect --processing-id PROCESSING_ID --json
```

Repeat the same `clean` command to resume. The job ID covers the completed import ID, policy, chunk schema version, and tokenizer fingerprint. Changing the execution thread count preserves the job ID and logical output. A custom tokenizer is read from a local Hugging Face or M108 byte-level BPE JSON file. Its SHA-256 identifies the exact artifact used. Keep that file for resume. Padding, truncation, and injection of special tokens are disabled. Stochastic BPE dropout is rejected. The built-in Unicode word-boundary tokenizer offers an offline baseline. Select the target model's tokenizer when its token budget matters, and allow for model-specific prompt and special-token overhead during evaluation.

An M108 artifact contains exactly `"kind": "bpe"`, `"alphabet": ""`, and an ordered `"merges"` array of two-ID arrays. IDs 0, 1, and 2 are reserved for BOS, PAD, and UNK. IDs 3–258 represent bytes 0–255. Merge row `i` produces ID `259 + i` and must reference two earlier byte or merge IDs. Duplicate pairs, invalid references, and malformed rows are rejected.

`bde_core::processing::ByteBpe` matches CPython's Unicode 16.0.0 regex splitting for `\w+|\s+|[^\w\s]`. It encodes each piece as UTF-8 and applies the lowest-ranked available pair left to right within that piece. Encoding emits no reserved IDs. Decoding skips BOS and PAD, expands UNK to U+FFFD, and validates UTF-8 after concatenating the bytes. Decoding rejects unknown IDs, invalid UTF-8, and output above 32 MiB. Python runtimes with a different Unicode database may classify newly assigned characters differently. The processing pipeline applies its configured cleaning and chunking around this codec.

M108 processing jobs and chunk shards record `m108-byte-bpe-v1:sha256:<hex>` as the tokenizer identity. New shards also expose `bde.tokenizer_format` for each supported tokenizer. HF and built-in Unicode processing IDs retain their existing identities for checkpoint compatibility. The reference repository is only needed to regenerate parity vectors. [Parity and benchmark commands](benchmarks/m108-tokenizer.md)

A processing policy TOML file accepts these defaults:

```toml
target_tokens = 768
max_tokens = 1024
min_tokens = 1
min_letter_percent = 0
trim_lines = true
strip_controls = true
exact_dedup = true
near_distance = 3
```

Text is normalized to NFC with LF line endings. Optional cleaning trims lines and strips controls except tabs and line breaks. Chunks prefer paragraph boundaries near the target, then nearby whitespace where practical. Each selected slice is re-tokenized to enforce the maximum. Filtering uses minimum chunk length and the percentage of non-whitespace characters that are letters. Original documents and ingestion provenance remain in their original shards.

Exact deduplication compares SHA-256 of normalized chunk text. Near deduplication uses 64-bit SimHash over lowercased Unicode word trigrams and compares signatures within one processing job. Each accepted chunk contributes to the index. The first accepted chunk in source order wins. Four on-disk 16-bit band indexes retrieve candidates, and exact Hamming distance verifies them. At distances up to 3, at least one band must match. This gives complete retrieval within the signature threshold without an in-memory index. SimHash itself is approximate and skips chunks with fewer than five words. Dense bands can still increase lookup time. Use `near_distance = 0` to disable it. Both duplicate settings apply at chunk level within one import and policy.

`processing::Processor` exposes `run`, `inspect`, and `shard`. The progress callback runs when the job is staged and after each committed input shard. It can pause processing at those boundaries. Up to 16 documents are prepared at a time on a dedicated Rayon pool capped at 16 threads. SQLite retains the deduplication index and checkpoint. Parquet output is flushed incrementally. BDE publishes and syncs the derived file before committing the checkpoint and deduplication changes together. After a rollback or process exit, it starts at the next uncommitted input shard and can replace an uncommitted output file at that slot.

Committed chunk Parquet files are stored under `data_dir/processing/PROCESSING_ID`. Enumerate sequences below `next_shard` through `Processor::shard`. A committed source shard may yield an empty chunk shard. Each chunk carries a stable chunk ID, the parent document ID, source-relative ordinal within the normalized document, UTF-8 byte offsets in the normalized text, text hash, and token count. File metadata identifies the parent import, tokenizer, processing job, and chunk schema. Logical output order and contents are reproducible for a fixed build and policy. Parquet file bytes can vary.

## Teacher inference

`bde_core::inference::Backend` defines device discovery, model loading, ordered text generation, and unloading. `Transformers` implements it using the supervised Python worker. One instance holds one model at a time. Use `unload` to release model and tokenizer references and clear the accelerator cache, or `shutdown` to release the process and runtime context as well.

Install a platform-appropriate PyTorch build in the Python environment you pass to `WorkerConfig`. The reference environment used PyTorch 2.14.1, Transformers 5.13.0 and Accelerate 1.16.0. The base Rust build and standard worker requests require no ML dependencies. Set a worker deadline appropriate for model loading and generation. The benchmark uses 300 seconds per request.

`ModelOptions` accepts a local checkpoint path or an already-cached Hugging Face model identifier and optional revision. The worker uses local files only, disables remote model code, and loads safetensors. Model input is plain text. Construct chat templates or task prompts before invoking the backend. Text generation expects a Transformers causal-language-model implementation. Model access and any download are explicit commands outside inference.

The backend verifies devices and dtypes with a small allocation and matrix multiplication. A verified device only establishes that the probe ran. A successful model load and generation establish compatibility for a specific model, runtime, precision and configuration. Automatic device selection prefers a verified accelerator and tries BF16, FP16, then FP32 when selecting its dtype. CPU auto precision prefers FP32. Explicit device and precision settings bypass automatic choice. Device names include `cpu`, `rocm:0`, `cuda:0`, and `xpu:0` when the corresponding runtime exposes them.

A request has one bounded JSONL frame, and at most one request is active in a worker. Generation preserves prompt order, left-pads each group, validates context and input length, and caps group size by both model settings and padded input-plus-output tokens. Greedy decoding is selected with temperature zero. The worker reduces its session batch ceiling on a PyTorch out-of-memory error and retries the failed group, stopping with a structured error at batch size one. Those in-process retries can advance the random number generator when sampling. A transport failure or timeout discards the worker. The caller must reload its model and explicitly decide whether to replay the interrupted request.

The optional accelerator budget limits PyTorch allocator usage on devices exposing that control. VRAM consumed outside the allocator, such as runtime context and other processes, is outside the limit. The optional Linux host budget checks worker plus Rust-parent RSS at operation boundaries and between generation groups. It can reject further work, but transient allocations inside a third-party operation can exceed the sampled limit. RSS may count shared pages in each process. Worker peak RSS is process-lifetime high water. Accelerator peaks are scoped to load or one generation request and include the resident model. A hard host limit requires an external OS resource controller.

### CPU reference environment

Linux x86-64 with CPython 3.12 and glibc 2.28 or newer uses the hash-locked wheels in `requirements-cpu.txt`. From the checkout, with uv 0.13.4:

```sh
uv venv --python 3.12 target/cpu
uv pip sync --python target/cpu/bin/python --torch-backend cpu --only-binary :all: --require-hashes requirements-cpu.txt
PYTHON="$PWD/target/cpu/bin/python"
```

Use the interpreter in the worker configuration or with `--python`. CI installs this same lock and exercises the worker with a generated offline CPU fixture. To refresh the lock, update `requirements-cpu.in`, then run:

```sh
uv pip compile requirements-cpu.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 --torch-backend cpu --only-binary :all: --generate-hashes -o requirements-cpu.txt
```

For GPU or other platforms, install the [platform-specific PyTorch build](https://docs.pytorch.org/get-started/locally/) in a separate environment. Start with the Transformers and Accelerate versions in `requirements-cpu.in`. Record the chosen PyTorch build and pin the resolved packages for that environment. For the tested ROCm setup and inference checks, see the [BF16 validation guide](docs/bf16-validation.md).

### Verified hardware and reference performance

Linux CPU inference passed using the locked CPU environment and a small local GPT-2 fixture. The reference accelerator path passed on an AMD Radeon RX 9070 XT using ROCm. The worker chooses from runtime-verified devices and supports configurable precision, model, and budgets. CUDA and Intel XPU are supported by the device interface and remain unverified for this release.

On Linux with a Ryzen 7 7800X3D and RX 9070 XT, the isolated ROCm worker ran Qwen3.5-4B in BF16 using PyTorch 2.14.1, ROCm 7.2.53211, and Transformers 5.13.0. Inputs were synthetic, with 545 tokens per prompt and 32 generated tokens per sequence. The table reports median end-to-end RPC results over three runs after one warmup per batch. Model load is excluded. Tokens per second are summed across the batch.

| Batch | Median request time | Generated tokens/s |
| ---: | ---: | ---: |
| 1 | 1.27 s | 25.1 |
| 2 | 1.43 s | 44.8 |
| 4 | 1.75 s | 73.1 |
| 8 | 2.57 s | 99.7 |

See [ROCm setup, reproduction commands, and memory measurements](docs/bf16-validation.md) and the [mixed-GPU fallback investigation](docs/bf16-performance.md). These results describe the stated model, workload, and device isolation settings.

## Chunk quality evaluation

```sh
bde score --id PROCESSING_ID --policy criteria.toml --model-options teacher.toml \
  --batch-size 8 --python "$PYTHON" --worker-timeout-ms 300000 --json
bde inspect --evaluation-id EVALUATION_ID --json
bde inspect --evaluation-id EVALUATION_ID --records
bde select --evaluation-id EVALUATION_ID --policy selection.toml
```

Repeat the same `score` command to resume a partial evaluation. Use `inspect --records` for JSONL score and error records. `select` streams matching records as JSONL from a complete evaluation and requires only the local catalog. Thresholds are inclusive and all specified criteria must pass. An empty threshold table selects every successful record.

Example `criteria.toml` for the Qwen reference tokenizer:

```toml
[[criteria]]
id = "clarity"
instruction = "Rate clarity. Use 1 for unintelligible text, 2 for partly clear text, and 3 for clear, coherent text."
labels = [{ text = "1", value = 1.0 }, { text = "2", value = 2.0 }, { text = "3", value = 3.0 }]
```

Example `teacher.toml`:

```toml
model = "target/teacher-model"
revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
device = "rocm:0"
precision = "bfloat16"
cpu_threads = 4
max_input_tokens = 2048
```

Supply an exact cached model revision or an immutable local snapshot with an explicit revision identifier. The local revision is caller-declared. Keep local files unchanged for every use of that revision. All other fields use the defaults in `inference::ModelOptions`. Paths are relative to the current working directory.

Example `selection.toml`:

```toml
[minimums]
clarity = 2.25
```

### Scoring and persistence

`evaluation::Evaluator` accepts ordered chunks and returns structured, chunk-keyed numerical results or terminal row errors. The implementation validates reply identity, criterion completeness and uniqueness, finite values, and numerical ranges. Scores and safe error codes are stored in a versioned SQLite cache without copying document text. SQLite keeps the compact score records and checkpoints in one transaction per batch. Source text remains in its immutable Parquet shards. A per-job file lock prevents concurrent evaluation of the same job.

Job identity covers the processing job, scoring schema, criteria and label scale, evaluator configuration and model revision, and checkpoint batch size. The Transformers adapter also records the resolved device, precision, and runtime versions. Selection thresholds live outside the scoring identity. A failed request or interrupted batch retains the previous checkpoint. A retry may repeat the uncommitted batch. Incomplete jobs expose the last evaluator request error when available, and completed jobs retain terminal errors by chunk.

The Transformers evaluator runs a forward pass per criterion and batch and requests just the final-position logits. It disables the KV cache and gathers only the allowed label logits. Restricted softmax gives an expected numerical score on the configured scale. This avoids multi-token decode and free-form output parsing. One-token generation has much of the same prefill cost. It returns a sampled or greedy token instead of the restricted score distribution. Models must expose final-logit slicing. Labels must be distinct, ordinary single tokens that append to the exact prompt tokenization. For example, Qwen's bare digits work with the built-in prompt boundary. Leading-space digits tokenize differently and can fail validation.

Scores are model- and prompt-dependent judgments. The restricted distribution can assign a score even when the model would prefer an unlisted token. JSON framing helps distinguish source text from instructions, and text can still influence model judgments. Calibration and accuracy on natural corpora remain separate validation tasks.

To opt into native chat for numerical evaluation, add these fields to the same teacher TOML used by `score`:

```toml
prompt_format = "native_chat"
enable_thinking = false
```

The criterion prompt, label scale, and restricted expected-score calculation stay the same; the worker wraps that prompt as one user message and checks label-token boundaries after template rendering. Unsupported templates, thinking controls, or label boundaries fail explicitly. Native-chat evaluation provenance records the format, thinking setting, and template SHA-256, and these settings distinguish evaluation identities. Existing raw evaluation identities and score records remain compatible.

In a controlled nine-fixture Qwen3.5-4B BF16 ROCm diagnostic, native chat increased the mean unrestricted probability mass on the allowed labels from 0.397% for the plain prompt to 98.006%. This indicates better alignment with the requested label format in that fixture experiment; it is not calibrated confidence or evidence of general evaluation accuracy. Scores also varied with batch shape: batch size 4 differed from unpadded per-fixture results by up to 0.0593 on those fixtures. Keep batch shape consistent when comparing scores. Results depend on tokenizer template support, model, and runtime.

## Synthetic generation

```sh
bde generate --policy generation.toml --model-options teacher.toml \
  --python "$PYTHON" --worker-timeout-ms 300000 --json
bde inspect --generation-id GENERATION_ID --json
bde inspect --generation-id GENERATION_ID --records
```

Use the same teacher TOML fields documented for quality evaluation. The model must be available locally, and the revision must identify an immutable snapshot. Repeat the same generation command to resume, or change the `run` key to create a distinct job. A completed job reuses its existing results.

For an instruction-tuned checkpoint, add these fields to the model options for `generate`:

```toml
prompt_format = "native_chat"
enable_thinking = false
```

Native chat sends the structured task as a single user message and lets the checkpoint tokenizer add its assistant-generation prompt. The worker checks input, context, and padded batch limits on the formatted token IDs. Omit `enable_thinking` to use the template's default, or set it to `true` or `false` if the template renders the capability probe differently for those values. A missing template or unsupported thinking control fails explicitly. Templates that require other message roles or additional arguments may be incompatible.

The default `prompt_format = "raw"` preserves existing generation and scoring behavior and evaluation/job IDs. Native chat records its format, optional thinking setting, and template SHA-256 in generation or evaluation provenance, so switching formats or template revisions creates a different job. For `score`, the unchanged criterion prompt is wrapped as one user message before the forward-only label scoring; no token generation is added. Use an immutable checkpoint revision.

Responses must contain exactly one JSON object with the configured field names and types. Markdown fences, trailing prose, duplicate keys including nested keys, and schema mismatches fail validation. Native formatting improves the prompt boundary, and schema compliance still depends on the model and token budget. With `BDE_GENERATION_DIAGNOSTICS=1`, the CLI emits JSON-escaped previews of at most four malformed responses, up to 512 UTF-8 bytes each, on stderr. Previews can contain sensitive text. The default emits no previews, and the store records only the error code and available token counts.

Example independent plan:

```toml
run = "sample_independent"

[fields]
summary = "string"
tags = "array"

[parameters]
batch_size = 8
max_new_tokens = 128
temperature = 0.7
top_p = 0.95

[source]
mode = "independent"

[[source.tasks]]
id = "fictional_field_note"
instruction = "Write a short fictional field note and list two descriptive tags."
count = 10
```

See the [native chat smoke test](docs/native-chat-smoke.md) for the exact ROCm configuration and commands. See the [changelog](CHANGELOG.md) for release changes.

For the ROCm structured-generation smoke test, set the task count and batch size to four. With the pinned Qwen3.5-4B BF16 checkpoint on the isolated RX 9070 XT and hipBLASLt, a controlled worker comparison used seed 42, temperature 0.7, top-p 0.95, and 128 maximum new tokens. Times are single-batch wall times after model load.

| Prompt format | Input tokens per item | Valid records | Batch time |
| --- | ---: | ---: | ---: |
| Raw completion | 40 | 0/4 | 6.13 s |
| Native chat, template default | 50 | 0/4 | 4.97 s |
| Native chat, thinking disabled | 52 | 4/4 | 2.03 s |

The successful batch emitted 38–51 tokens per item. Both failing configurations hit the 128-token cap on all four items in this comparison. The shorter responses explain much of the timing difference. The unseeded CLI produced 3/4 valid records on each of two sampled runs and 4/4 when run with `temperature = 0.0`. These measurements cover the fictional field-note fixture. Use greedy decoding when repeatability matters, and inspect errors even when native formatting is enabled.

For grounded generation, replace the entire source section with:

```toml
[source]
mode = "grounded"
processing_id = "COMPLETED_PROCESSING_ID"
instruction = "Summarize the supplied source and list two descriptive tags."
```

Grounded jobs request one record per committed chunk in source order. Independent jobs request one record per configured task item. Supported top-level field types are `string`, `integer`, `number`, `boolean`, `object`, and `array`. All declared fields are required and extra fields are rejected. Each reply must be one JSON object of at most 128 KiB. Markdown, duplicate top-level keys, and type mismatches yield terminal error records. Array and object fields accept nested JSON without nested schema rules. Generation uses prompt instructions plus structural validation. A well-formed record still requires downstream content verification.

`generation::Generator` is the model-independent batch interface. The Transformers adapter uses the existing offline worker, inherited device and token budgets, and bounded protocol requests. It can split a batch to isolate a prompt or response limit. Transport and allocator failures leave the batch resumable. Temperature zero selects greedy decoding. Repeated independent items can yield identical output, and sampled batches replayed after interruption can yield different results.

### Provenance and recovery

The generation catalog and synthetic Parquet shards live under `data_dir/generation`. `GenerationStore::inspect`, `shard`, and `visit` expose job metadata and committed records independently of inference. The job records the immutable plan, generator identity, model revision, resolved runtime settings, and schema versions. Each synthetic row records its ordinal, input reference, prompt SHA-256, output SHA-256 for a successful reply, and token counts when provided. Grounded references include the processing job, chunk ID, and source text hash. Independent references include the task ID and zero-based task item. Original documents and chunks remain in their existing stores.

Each checkpoint owns one bounded Parquet batch. BDE syncs and publishes the file before atomically committing the manifest entry and cursor in SQLite. A per-job file lock prevents concurrent execution of that job. Readers consult the manifest, so a file orphaned by a failed catalog commit is invisible. Resume may rewrite that sequence and repeat the uncommitted inference. Earlier committed batches remain visible and immutable. Callers can pause at a checkpoint through the progress callback. CLI interruption uses the same resume path.

## Verification and corpus management

```sh
bde verify --policy verification.toml --json
bde inspect --verification-id VERIFICATION_ID --records
bde compose --policy corpus.toml --json
bde inspect --composition-id BUILD_ID --json
bde inspect --corpus-id VERSION --json
bde inspect --corpus-id VERSION --records
bde inspect --corpus-id VERSION --shards
bde versions --name example
bde audit --corpus-id VERSION --json
```

Example `verification.toml`:

```toml
exact_duplicates = true

[source]
kind = "chunks"
id = "COMPLETED_PROCESSING_ID"
```

Use `kind = "synthetic"` with a completed generation ID to check synthetic records. Built-in checks cover stored payload hashes, structure, configured synthetic output fields, and provenance. Grounded checks compare the source chunk ID and hash with the original chunk at the matching ordinal. Independent checks compare the recorded task and item with the generation plan. Exact duplicate detection is scoped to a verification job and keeps the first structurally valid occurrence. Validation leaves original and generated shards intact.

External validators implement `corpus::Validator` and declare an identity, revision, method, and configuration. The CLI uses built-in checks. All active findings are stored separately from the source data. An independent evidence validator supplies a stable reference to its evidence for a decisive finding. The caller is responsible for the evidence's independence and validity. Model opinions, including a model assessing its own output, use `ModelReview` and cannot produce a factual verification decision. Result status follows these rules:

- **Rejected** means a structural failure or an independent-evidence failure with an evidence reference.
- **Uncertain** means a check was inconclusive, a factual claim lacked an evidence reference, or a model opinion needs independent confirmation.
- **Verified** means at least one independent-evidence check passed with a reference and no finding caused rejection or uncertainty. This is scoped to the recorded checks and evidence.
- **Unverified** means no factual conclusion was reached. A structurally valid record with built-in checks alone has this status.

Example `corpus.toml`:

```toml
name = "example"
# parent = "PREVIOUS_FINALIZED_VERSION"
require_declared_license = false

[[sources]]
verification = "OPTIONAL_COMPLETED_VERIFICATION_ID"
evaluation = "OPTIONAL_COMPLETED_EVALUATION_ID"
allowed_statuses = ["verified", "unverified"]

[sources.source]
kind = "chunks"
id = "COMPLETED_PROCESSING_ID"

[sources.selection.minimums]
clarity = 2.25
```

Omit the optional job fields when unused, and omit score thresholds when there is no evaluation. Evaluations and verification jobs must match their source. Add another `[[sources]]` entry using `kind = "synthetic"` to explicitly include synthetic records. Generation errors and rejected rows are excluded. To include uncertain rows, list that status explicitly. Incompatible source licenses are rejected. With `require_declared_license = true`, each source must trace to an import with a declared license. Independent synthetic sources lack import license provenance in this schema.

### Storage, lineage, and recovery

`corpus::Catalog` keeps verification checkpoints, findings, build state, and finalized manifests in SQLite. A manifest consists of a summary, ordered row references, and physical SHA-256 checksums for all scanned input shards. References identify source, shard, row, record ID, logical payload hash, and verification status. They point to existing immutable Parquet files. Finalization hashes the serialized schema version, plan, resolved provenance, statistics, shard checksums, and references in canonical order. SQLite prevents ordinary updates and deletes of finalized entries. A changed plan makes a new version. An optional parent identifies an existing finalized version with the same corpus name.

Manifest inspection reports selected and excluded counts, original and synthetic counts, verification statuses, payload byte totals and range, and known original token counts. The manifest keeps import and generator provenance, scoring and verification job references, and relevant schema versions. Those linked catalogs and source files are part of the audit trail. Rebuilding the same plan against the same committed artifacts gives the same version. Recreating stochastic source artifacts or rewriting Parquet bytes can change the version.

Repeat `verify` or `compose` with the same inputs to resume. The core callbacks can pause after durable source shards. Each shard's results and checkpoint commit together. A failure in a validator replays that uncommitted shard. A temporary disk-backed ordinal index supports grounded verification and is rebuilt on resume. The catalog serializes writers during shard validation and composition. For long-running validators, a shard can hold the writer lock until that transaction ends.

`audit` recomputes the manifest digest and checks current physical shard bytes against the recorded hashes. Keep the manifest catalog and all referenced source files available. The audit detects integrity changes and leaves semantic verification to the recorded validators.

## Export a finalized corpus

```sh
bde export --corpus-id VERSION --format jsonl --output export-jsonl
bde export --corpus-id VERSION --format parquet --output export-parquet
bde check-export --output export-parquet --json
```

On Unix BDE creates owner-only store and export directories (mode `0700`) and data files (mode `0600`, subject to the umask). Writable roots must be owner-only. Before continuing work in an older store or resuming an older export, restrict the root with `chmod go-rwx` and review permissions on any copies already outside it. BDE leaves existing modes untouched. The initial release supports Linux only. Permission enforcement on non-Unix systems is outside release scope.

For intentional sharing, verify a completed export, make a separate copy, and grant the intended recipients access to that copy through your OS. Keep the live store and export working directory private.

Use a new or empty output directory whose parent exists. A bundle is complete when `manifest.json` is present. `files.jsonl` lists relative file paths, row counts, sizes and SHA-256 digests. The manifest pins the inventory digest, total rows and bytes, export schema version, and original corpus summary. JSONL writes `data/records.jsonl`. Parquet writes numbered Zstandard parts to bound writer memory. Read only the files listed in the inventory.

Both formats preserve corpus order, corpus version, source ID and index, physical source shard and row, record ID, content digest, verification status and the synthetic flag. Original chunks carry `text`, parent `document_id`, and `token_count`. Synthetic rows carry the configured structured `payload` and `origin` as JSONL objects. Parquet represents these two fields as nullable UTF-8 JSON in `payload_json` and `origin_json`. Consumers choose how to map synthetic payloads to training examples. Exports contain selected data and should be handled with the same privacy and licensing rules as their sources.

The writer checks the corpus manifest, pinned shards and selected payload hashes before committing the bundle. Use the same version, format and output path to restart an interrupted export from the beginning. Published bundles are checked and reused. Changing the corpus version or format requires another directory. Publication uses a no-clobber manifest write and requires a local filesystem that supports it. `check-export` validates byte integrity offline, without the source catalog. Hashes detect corruption and do not authenticate a manifest supplied by another party. Linux interruption was tested. Power-loss behavior depends on the filesystem and platform.

See the [BMTE handoff contract](docs/bmte-integration.md) for the interfaces inspected and the remaining adapter decision.

## Security, privacy, and release scope

BDE uses local storage and inference. It has no telemetry, uploads, or cloud inference. Remote dataset fetching and model acquisition require explicit user action. Treat source content and model outputs as untrusted data. Model scores and structural checks provide evidence for selection, with factual verification limited to what the configured validators establish.

The security model assumes a trusted local operator, BDE process, catalog, and store parent. Private Unix permissions restrict access from other local accounts. Snapshot SHA-256 and export checksums verify integrity against trusted metadata. See [storage and recovery](#storage-and-recovery) for concurrency and staging limits.

The release scope is the Linux CLI and source distribution. Non-Linux permissions and portability are outside that scope. The checked-in lock covers the reference CPU environment. Hardware-specific accelerator dependencies remain user-managed.

The Apache-2.0 project license covers BDE code. For binary distributions, collect the licenses, copyright notices, and applicable NOTICE files for the exact dependencies included in the artifact. A distribution that bundles Python wheels also needs to retain their license files and satisfy any applicable source-availability requirements, including for MPL-2.0 components such as certifi. Accelerator environments may add vendor-specific obligations. The CPU requirements lock is an installation recipe for separately distributed upstream wheels.

The built-in importer accepts UTF-8 JSONL. Parquet is supported for internal storage and exports.

## Offline CPU quickstart

Install the [locked CPU environment](#cpu-reference-environment) first and set `PYTHON="$PWD/target/cpu/bin/python"`. From the source checkout:

```sh
"$PYTHON" benchmarks/teacher_fixture.py target/release-teacher --structured-output
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PYTHON" benchmarks/release_pipeline.py "$(command -v bde)" "$PYTHON" target/release-teacher
```

The script creates a temporary store, runs ingestion through both export checks, and prints JSON timings and record counts. It uses generated input and a tiny local GPT-2 checkpoint, with no dataset or model download. Expect 1,024 input documents and 2,176 exported records. On Linux with a Ryzen 7 7800X3D and Btrfs, the installed 0.1.0 CLI ran the pipeline in 14.0 s at 366.5 MiB peak child RSS. Timing excludes fixture creation. The fixture uses deliberately repetitive output. Its timings and file sizes describe this smoke test.

For measurements of ingestion, cleaning, scoring, generation, and corpus composition on larger fixtures, see the [pipeline benchmarks](docs/pipeline-benchmarks.md).

## Roadmap

Version 0.1.2 provides the CLI and reusable Rust interfaces, including M108 byte-level BPE processing and opt-in native-chat numerical evaluation. A graphical interface and additional inference backends are future work. The [BMTE handoff](docs/bmte-integration.md) describes the adapter still needed for direct integration.

### Release follow-ups

- Add a configurable end-to-end remote download deadline covering connection, response headers, and body. The current connection and body timeouts are separate. A slow request can occupy the store's remote staging slot until it fails or is canceled.
- Add a subprocess contention regression for the remote staging lock. The current regression uses separate store connections in one process. Exercise a competing CLI process and lock release after the active downloader exits abruptly.

## License

BDE is licensed under the [Apache License, Version 2.0](LICENSE). Datasets and model checkpoints retain their own licensing terms.
