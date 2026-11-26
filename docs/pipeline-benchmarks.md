# Pipeline benchmark results

These development measurements describe the listed fixtures, platforms, and runtimes. For the isolated ROCm reference and release smoke test, see the [README](../README.md) and [BF16 validation](bf16-validation.md).

## Ingestion benchmark

```sh
cargo build --release --locked
python3 benchmarks/ingest.py --work-dir . --rows 32768 --address-space-mib 128
python3 benchmarks/ingest.py --work-dir . --address-space-mib 128
```

Measured on Linux 7.2.15 with a Ryzen 7 7800X3D, 32 GB RAM, Btrfs workspace storage, Rust 1.99.1, and Python 3.14.8. Each run used a fresh store and a deterministic synthetic corpus with 80–439 words plus metadata per record. Wall time includes CLI startup, source staging and hashing, Parquet encoding, durability operations, and catalog commits. It excludes fixture generation. Peak RSS is the ingestion child's Linux `ru_maxrss`. Both runs used a 128 MiB address-space limit. Fixture generation immediately preceded ingestion, so these runs may benefit from the page cache.

| Rows | Input | Wall time | Rows/s | Input MiB/s | Peak RSS | Shards |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 72,333,025 bytes | 0.558 s | 58,763 | 123.71 | 27.22 MiB | 9 |
| 262,144 | 580,048,400 bytes | 3.923 s | 66,814 | 140.99 | 61.35 MiB | 70 |

The larger input produced 112,975,387 bytes of Parquet and exceeded the process address-space limit by more than four times. These are local synthetic workload measurements. Input composition, storage, and cache state can affect throughput and memory use.

## Processing benchmark

```sh
cargo build --release --locked
python3 benchmarks/process.py --work-dir .
```

The benchmark stages an identical deterministic synthetic JSONL corpus in a fresh store for each worker count. It measures the release CLI from Parquet input through normalization, chunking, filtering, deduplication, Parquet output, and durable checkpoint updates. It excludes fixture generation and ingestion. Linux `wait4` reports peak RSS per CLI process. Source MiB/s is based on the original JSONL byte size. Input files may benefit from the page cache because processing follows ingestion.

Measured on the same Ryzen 7 7800X3D and Btrfs host as ingestion, using Rust 1.99.1. The 65,536-document workload contained 144,669,056 bytes of source JSONL. All runs retained 65,536 chunks. These are single-run measurements per worker count.

| CPU workers | Wall time | Documents/s | Source MiB/s | Peak RSS |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.680 s | 4,791 | 10.09 | 25.21 MiB |
| 2 | 10.404 s | 6,299 | 13.26 | 25.20 MiB |
| 4 | 10.683 s | 6,135 | 12.91 | 26.04 MiB |
| 8 | 8.497 s | 7,713 | 16.24 | 26.31 MiB |

Eight workers delivered 1.61× the one-worker throughput. Deduplication decisions and publishing run serially to preserve source order. Results depend on tokenizer costs, disk I/O, and signature bucket density.

With 128 seeded synthetic pairs per class, default settings detected 128 exact repeats, 128 case-and-punctuation variants, and 19 variants with three word substitutions. The 128 unrelated pairs produced zero detections. The word-edit fixture shows low recall for that edit pattern. These measurements do not establish accuracy on a natural corpus.

A separate four-worker run with `--workers 4 --address-space-mib 128` completed the same workload in 12.061 seconds at 5,434 documents/s and 25.48 MiB peak RSS. This limit was applied to the processing CLI. Actual process memory depends on the chosen tokenizer and document sizes.

## Evaluation benchmarks

```sh
cargo run --release --locked -p bde-core --example evaluation_bench -- 65536
cargo run --release --locked -p bde-core --example label_bench -- \
  "$PWD/target/teacher-model" "$PYTHON" rocm:0
```

The mock benchmark uses an isolated synthetic fixture, two criteria, and batches of 32. Its pipeline timing starts after chunk preparation and includes result decoding, validation and durable checkpoint commits. Restart timing includes catalog reopen and the first resumed commit. The standalone parsing measurement uses one short two-criterion reply. Process peak RSS includes fixture ingestion and chunk preparation.

On the Ryzen 7 7800X3D and Btrfs reference host, the mock benchmark committed 65,536 chunks at **1,814 chunks/s**, with **24.49 MiB** process peak RSS. It paused after committing 32,768 chunks and evaluated exactly the remaining 32,768 after restart. The first resumed commit took **16.26 ms** after reopening was initiated. The short structured reply parser handled **4.07 million replies/s** in memory. Offline threshold selection scanned **2.60 million rows/s** on the warm catalog.

This earlier scoring run used the RX 9070 XT and the reference BF16 runtime. Its generation baseline predates the isolated ROCm measurements in the README. It compares matching plain-text prompts with one warmup and three measured requests per batch and method. Times are median Rust RPC latencies and exclude model load. Throughput counts input prompts, including for the generation baselines.

| Batch | Method | Median latency | Prompts/s | Peak PyTorch VRAM reserved |
| ---: | --- | ---: | ---: | ---: |
| 1 | Restricted label logits | 0.469 s | 2.13 | 7.94 GiB |
| 1 | One generated token | 0.472 s | 2.12 | 7.99 GiB |
| 1 | Up to 16 generated tokens | 5.099 s | 0.20 | 7.99 GiB |
| 4 | Restricted label logits | 1.126 s | 3.55 | 8.23 GiB |
| 4 | One generated token | 1.291 s | 3.10 | 8.38 GiB |
| 4 | Up to 16 generated tokens | 6.262 s | 0.64 | 8.37 GiB |

The forward-only path took one forward pass per measured batch for a single criterion. At batch 4, it processed **5.56×** as many prompts per second as the up-to-16-token baseline, which emitted 46 tokens total per measured batch before its stopping conditions. Both methods have prefill cost, and multiple independent criteria currently require separate forward passes. Peak Qwen worker RSS was **9.19 GiB**, including model loading.

## Generation benchmark

```sh
cargo run --release --locked -p bde-core --example generation_bench -- independent 16384 32
cargo run --release --locked -p bde-core --example generation_bench -- grounded 16384 32
```

Both modes use 16,384 isolated test records with the same compressible 622-byte mock JSON payload. Timings include result validation and hashing, Parquet compression and file sync, and catalog commits. They exclude fixture preparation and real model inference. Peak RSS covers the whole benchmark process. The grounded run includes source preparation in its RSS high-water mark.

Measured on the Ryzen 7 7800X3D and Btrfs reference host:

| Mode | Durable records/s | Peak RSS | First resumed commit | Parquet | Shards |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 1,397 | 12.52 MiB | 24.19 ms | 2.02 MiB | 512 |
| Grounded | 1,444 | 18.14 MiB | 21.84 ms | 3.18 MiB | 512 |

Both runs paused after 8,192 durable records and dispatched only the remaining 8,192 requests on resume. The mock generator took under 2 ms in each run. The measured wall times of 11.73 seconds independent and 11.35 seconds grounded are pipeline timings, including durable writes. These single runs do not establish a speed advantage for either mode. The catalog occupied 60 KiB in each run. Readback exceeded 211,000 records/s on the warm cache. Small batches increase the number of shard files and syncs. The fixture's repetitive data compresses more readily than typical model output.

## Corpus benchmark

```sh
cargo run --release --locked -p bde-core --example corpus_bench -- 32768
```

The benchmark uses 32,768 isolated original chunks, deterministic built-in verification, an exact duplicate index, and reference-only composition. Fixture creation and chunk processing are outside the timed operations. Peak RSS includes the whole process. Inspection and audit use the warm local cache. The benchmark pauses at the halfway checkpoint, reopens the catalog, and resumes. The test suite separately exercises abrupt process exit, transaction rollback, rebuilt manifest identity, and altered shard detection.

Measured on the Ryzen 7 7800X3D and Btrfs reference host:

| Operation | Result |
| --- | ---: |
| Deterministic verification | 63,107 rows/s |
| Composition through finalization | 58,212 rows/s |
| Manifest finalization | 37.11 ms |
| Manifest summary inspection, mean of 1,000 calls | 15.56 µs |
| Streaming reference inspection | 3.32 million references/s |
| Manifest and physical shard audit | 22.04 ms |
| First durable commit after resume | 46.21 ms |
| Whole-process peak RSS | 23.39 MiB |

The build resumed after 16,384 committed references and selected the remaining 16,384 exactly once. The catalog occupied 48.35 MiB for findings, duplicate hashes, row references, and indexes. It stored no copy of the source payloads. Original token totals sum the counts from the originating tokenizers identified in each source descriptor.
