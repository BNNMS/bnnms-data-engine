# BDE-PERF-003 — Scoped BF16 validation

Production inference and the checkpoint were unchanged. The benchmark uses BDE's normal persistent worker, verified ROCm selection, greedy synthetic requests, and the pinned local Qwen3.5-4B checkpoint `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The reference host is the Ryzen 7 7800X3D and Radeon RX 9070 XT with 16 GiB-class VRAM. The worker reported PyTorch 2.14.1, HIP 7.2.53211, Transformers 5.13.0, BF16, one visible ROCm GPU and hipBLASLt.

## Reproduction

Set `MODEL` to the local pinned checkpoint, `PYTHON` to its ROCm Transformers environment, and `ROCM_GPU_UUID` to the accelerator UUID reported by ROCr. Unset conflicting visibility masks before launching. See [PERF-001 and PERF-002](bf16-performance.md) for the device scope contract and bottleneck attribution.

```sh
export BDE_ROCM_DEVICE="$ROCM_GPU_UUID"
REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
BDE_TEST_TEACHER_PYTHON="$PYTHON" BDE_TEST_TEACHER_MODEL="$MODEL" \
  cargo test --locked --offline --test inference real_rocm_recovers_from_allocator_budget_failure -- --ignored
cargo run --release --locked --offline -p bde-core --example teacher_bench -- \
  "$MODEL" "$PYTHON" rocm:0 "$REV" > target/perf003-reference.jsonl
cargo run --release --locked --offline -p bde-core --example perf_matrix -- \
  "$MODEL" "$PYTHON" "$REV" 60 > target/perf003-matrix.jsonl
```

The allocator regression deliberately fails a model load with a 128 MiB budget, then reloads and unloads successfully in the same worker at a 14 GiB budget. It passed under GPU isolation.

Each measured case used one warmup then three trials. Latency is median wall time around the Rust RPC. Generation throughput counts actual output tokens across the batch, so early EOS can change the number generated. The final sustained test repeats one warmed case in a single worker for at least 60 seconds. Memory figures use PyTorch's request peak allocated bytes unless stated otherwise. Reserved bytes also include cached allocator blocks from previous cases. Worker RSS high water includes loading and loading-related host buffers. Sampled whole-board VRAM includes driver, display and other processes.

## Reference regression rerun

545 input tokens and 32 output tokens per sequence, with the same prompt family as BDE-004.

| Batch | Median latency | Generated tokens/s |
| ---: | ---: | ---: |
| 1 | 1.222 s | 26.20 |
| 2 | 1.370 s | 46.71 |
| 4 | 1.659 s | 77.17 |
| 8 | 2.460 s | 104.04 |

The three output digests matched within every batch size. The batch-8 result is **5.18×** the BDE-004 result of 20.07 tokens/s on the old fallback path. This comparison uses a historical baseline.

## Reference runtime settings

```toml
# Teacher model options for this host
device = "rocm:0"
precision = "bfloat16"
cpu_threads = 4
max_batch = 8
max_input_tokens = 2048
max_padded_tokens = 8192
gpu_budget_bytes = 15032385536
host_budget_bytes = 21474836480
```

Set the model path and revision to the pinned local snapshot. Use `BDE_ROCM_DEVICE` with the selected accelerator UUID. These values describe the tested reference envelope. GPU limits are per-worker PyTorch allocator budgets, and host budgets are sampled. Neither accounts for all other processes. Measure capacity again before running multiple workers or increasing the context length.

For roughly 545-token requests with 32 output tokens, use batch 4 as a latency-throughput compromise and batch 8 when throughput matters more. Keep batch 1 for interactive latency. For prompts near 2,000 tokens, plan for batch 4 or fewer at this padded-token budget. Batch admission uses the longest prompt in each group plus the generation limit, multiplied by group size. Group similar lengths and keep the output limit relevant to the task. Use forward-only scoring when the rubric fits single-token labels. For 545-token scoring, batch 4 was slightly faster overall than batch 8 and used less memory. Keep the batch policy fixed when numerical score consistency matters.

## Generation matrix

| Requested batch | Input tokens per prompt | Output cap | Median latency | Generated tokens/s | Peak allocated VRAM | Effective batch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 127 | 32 | 1.118 s | 28.63 | 7.97 GiB | 1 |
| 1 | 545 | 1 | 0.198 s | 5.06 | 8.07 GiB | 1 |
| 1 | 545 | 16 | 0.695 s | 23.03 | 8.07 GiB | 1 |
| 1 | 545 | 32 | 1.217 s | 26.29 | 8.07 GiB | 1 |
| 1 | 545 | 64 | 2.270 s | 28.19 | 8.07 GiB | 1 |
| 1 | 1953 | 32 | 1.638 s | 19.53 | 8.39 GiB | 1 |
| 2 | 545 | 32 | 1.375 s | 46.55 | 8.23 GiB | 2 |
| 4 | 127 | 32 | 1.277 s | 100.21 | 8.15 GiB | 4 |
| 4 | 545 | 32 | 1.659 s | 77.17 | 8.54 GiB | 4 |
| 4 | 545 | 128 | 5.127 s | 99.86 | 8.54 GiB | 4 |
| 4 | 1953 | 32 | 3.335 s | 38.38 | 9.80 GiB | 4 |
| 8 | 545 | 32 | 2.459 s | 104.09 | 9.16 GiB | 8 |
| 8 | 1953 | 32 | 6.698 s | 38.22 | 9.80 GiB | 4 |

All three output digests matched within each matrix case.
A request for eight 1,953-token prompts ran as two groups of four under the 8,192 padded-token cap. The worker split the request at admission, before allocation.

## Forward-only scoring

Each request scores one criterion against three single-token labels.

| Batch | Input tokens per prompt | Median latency | Prompts/s | Peak allocated VRAM | Forward passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 127 | 0.106 s | 9.47 | 7.94 GiB | 1 |
| 1 | 545 | 0.197 s | 5.07 | 8.02 GiB | 1 |
| 4 | 545 | 0.542 s | 7.38 | 8.37 GiB | 1 |
| 8 | 545 | 1.123 s | 7.12 | 8.83 GiB | 1 |
| 4 | 1953 | 2.179 s | 1.84 | 9.49 GiB | 1 |
| 8 | 1953 | 4.363 s | 1.83 | 9.49 GiB | 2 |

Label logits matched exactly across repeated trials within each case.
Changing batch shape produced a maximum absolute logit difference of 0.187500 on shared prompts. The winning label was unchanged on every shared prompt.

## Sustained operation and memory

The 2,657-token input was refused with `input_token_limit` under the 2,048-token cap. The same worker then accepted the warmed batch-4, 545-input, 32-output workload. It completed **36 requests and 4,608 generated tokens over 60.06 s** at **76.72 tokens/s**. Median latency was **1.661 s**, with a nearest-rank p95 of **1.717 s**. Each response matched the earlier matrix digest for that shape. The run recorded no unexpected worker or allocator failure.

Peak matrix allocation was **9.80 GiB**, and peak reservation was **10.69 GiB**. Whole-board VRAM peaked at **13.05 GiB** in samples from the accelerator's Linux `mem_info_vram_used` sysfs file taken about every 200 ms. This is a sampled, whole-device reading. Worker lifetime peak RSS was **9.34 GiB**, including model load. The highest sampled post-request worker RSS was **2.01 GiB** and the Rust parent was about **3.4 MiB**. During the sustained segment, current allocator usage stayed at **7.91 GiB** and worker RSS ranged from **2055.9 to 2055.9 MiB**. Model unload returned reserved memory to **76 MiB** before shutdown.

## Release assessment

The scoped path is ready for opt-in use on this tested Linux ROCm configuration. The admission cap, rather than observed allocator exhaustion, was the limit for the largest requested batch. Long-prompt prefill and the existing gated-delta and convolution fallback paths remain the main follow-up areas. The minute-long run establishes short-run stability. Physical maximum context, extended thermal behavior, simultaneous workers, and other GPUs remain unverified.
