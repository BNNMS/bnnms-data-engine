# BDE-PERF-001 — Qwen3.5-4B BF16 on the RX 9070 XT

## Root cause

PyTorch's BLAS selection considered every visible HIP device. This host exposed the RX 9070 XT (`gfx1201`) and an integrated GPU (`gfx1036`). With both visible, PyTorch chose hipBLAS/rocBLAS. Explicitly requesting hipBLASLt returned the same fallback and emitted an unsupported-architecture warning. With only `gfx1201` visible, the same build selected hipBLASLt by default. Selecting `rocm:0` for model placement alone leaves both devices visible. See the [installed PyTorch revision's BLAS selection code](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/Context.cpp#L484-L529).

A batch-1 trace of prefill plus three cached decode steps recorded **1.388 s** of summed device kernel time. The three dominant BF16 contraction symbols accounted for **1.252 s (90.2%)**. The symbols were present in the installed rocBLAS `TensileLibrary_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1201.hsaco`. Disassembly of the three symbols showed vector FP32 FMA and zero WMMA or MFMA instructions. With hipBLASLt selected, the same workload's trace recorded **0.298 s** of summed kernel time and showed hipBLASLt `MI16x16` contraction kernels.

All **8,411,502,592 parameter bytes** were BF16 on `cuda:0` (PyTorch's name for the HIP device). There was no CPU parameter offload. In the slow trace, HIP copy APIs reported about 8.7 kB host-to-device and 32 bytes device-to-host, with a much larger device-to-device/default-kind category. Those counts cover the profiled request after loading. Neither a device placement mistake nor recurring weight transfers explain the slow path.

## Request measurements

Ryzen 7 7800X3D, RX 9070 XT, PyTorch 2.14.1 (HIP 7.2.53211), Transformers 5.13.0, pinned Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Prompts were synthetic and contained 545 tokens per sequence. Greedy generation emitted 16 tokens per sequence. Weight storage and requested model dtype remained BF16. Direct runs used the same `Teacher` methods and model with no subprocess or JSONL protocol. The production worker ran through the Rust example. Load time is excluded.

| Batch | Direct, both GPUs visible | Worker, both GPUs visible | Worker RPC outside inference timer |
| ---: | ---: | ---: | ---: |
| 1 | 4.861 s | 4.783 s | 0.595 ms |
| 4 | 6.227 s | 6.232 s | 0.630 ms |
| 8 | 8.252 s | 8.261 s | 0.627 ms |

Wall times are medians of two direct or three worker trials after a warmup. Sub-millisecond RPC residual includes request and response handling around the worker's inference timer. Variation between runs is larger than that residual. The BDE-004 and BDE-005 results remain valid for their original environments.

In a same-process, single-visible-GPU A/B, explicitly selecting legacy hipBLAS took **4.873 s**, while selecting hipBLASLt took **0.707 s** (**6.89×**). The six decoded outputs matched on this fixture. In the unchanged worker, making only the RX 9070 XT visible raised batch-1 throughput from **3.35 to 22.66 generated tokens/s** (**6.77×**). The faster worker took **0.706 s**. These checks establish the effect of backend selection on the full request.

### Prefill, decode, and scoring

Events bracketing the model forward pass measured these representative timings. Decode values are the median of 15 cached forwards. A GPU event interval can include time when the stream waits for host launches. These phase samples were taken in separate rounds from the A/B and are not expected to add up to its medians.

| Batch | Legacy prefill | Legacy decode step | hipBLASLt prefill | hipBLASLt decode step |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 597 ms | 283 ms | 272 ms | 48 ms |
| 4 | 1,992 ms | 282 ms | 781 ms | 53 ms |
| 8 | 3,958 ms | 285 ms | 1,570 ms | 68 ms |

Batch-1 slow generation spent about 88% of its timed forward span in cached decode. Prefill accounted for nearly half of that span by batch 8. The BDE-005 label-logits workload skips autoregressive decoding, so it benefits through prefill alone. A single-process BLAS A/B using the BDE-005 fixture measured **410 → 182 ms** at batch 1 (**2.25×**) and **1,129 → 321 ms** at batch 4 (**3.52×**), medians of three calls after warmup.

The legacy trace had 24,395 GPU kernel dispatches. Eleven stream synchronizations accounted for 1.090 s of host wait, much of it overlapping GPU work already counted above. The same workload with hipBLASLt reduced stream wait to 0.100 s while the kernel count stayed the same. Synchronization is a visible consequence of waiting for the slow kernels, and its durations are not additive with device time. The warm legacy trace showed the full-attention kernel path by observing 32 `attn_fwd.kd` launches totaling 3.71 ms. Qwen's other **24 of 32 layers** still used the PyTorch chunk/recurrent gated-delta and convolution fallbacks because the optional libraries were absent. After the BLAS improvement, kernels correlated to those three fallbacks totaled **127.8 ms of 298.2 ms** of device work in the scoped trace. Chunk gated-delta alone accounted for **113.5 ms**. The attribution uses HIP launch correlation inside profiler ranges and does not add the overlapping GPU annotation durations.

### Memory throughput

On a BF16 projection with one row and a 2,560 × 9,216 weight matrix, event latency fell from **1.239 ms to 0.099 ms**. Logical weight bytes divided by time rose from **38 to 478 GB/s**. A large device-to-device copy delivered **554 GB/s** read-plus-write in the legacy run and **321 GB/s** in the isolated run. Those copies use a different execution path and are hardware sanity checks. The [board's nominal peak is 640 GB/s](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html).

One model-sized logical parameter read per batch-1 decode step corresponds to roughly **30 GB/s** on the slow path and **175 GB/s** in the isolated phase sample. These figures are work-rate proxies. Tensor cache residency, repeated reads, and other memory traffic prevent interpreting them as measured DRAM utilization. The `FetchSize` hardware-counter attempt on the representative projection failed with a HIPBLAS internal error under rocprofv3. Physical model DRAM utilization remains unmeasured. The successful A/B and the fallback disassembly establish poor kernel selection without requiring a DRAM-saturation claim.

## Remedies in priority order

| Rank | Remedy | Expected impact and cost |
| ---: | --- | --- |
| 1 | Isolate the selected accelerator for a worker process, using the verified device mapping for that host. Longer term, validate a PyTorch build or upstream change that makes BLAS selection device-aware on mixed architectures. | Highest. The launch-only A/B measured a 6.77× batch-1 worker improvement. Low operational cost for explicit isolation. Higher implementation and cross-device validation cost for a general fix. |
| 2 | Validate fused gated-delta and causal-convolution kernels on `gfx1201` before opting in. Prioritize chunk gated-delta for scoring and large prefill. | Meaningful after fixing BLAS. Roughly 43% of the optimized short trace's device time was in the measured fallback ranges. Medium to high cost for ROCm compatibility and output parity testing. This share is not an end-to-end speedup forecast. |
| 3 | Tune request sizing and use existing forward-only label scoring when the task permits. | Workload-dependent, low cost. The isolated direct run reached about 52 generated tokens/s at batch 8, with higher per-request latency. More batching increases prefill and memory work. |
| 4 | Re-profile the remaining launch gaps, scalar stopping checks and Python paths before changing worker scheduling or the decode loop. | Lower priority. The protocol cost was sub-millisecond, and more than 90% of slow-path device time was in three kernels. Decode-loop changes have a higher correctness cost than the measured worker overhead warrants. |

## Reproduction

Use the BDE-004 local checkpoint and Python environment. The ordinal below was verified for this machine. Confirm accelerator mappings before repeating the isolation test elsewhere.

```sh
export HF_HUB_OFFLINE=1
"$PYTHON" benchmarks/bf16_profile.py "$MODEL"
ROCR_VISIBLE_DEVICES=0 "$PYTHON" benchmarks/bf16_profile.py "$MODEL"
ROCR_VISIBLE_DEVICES=0 "$PYTHON" benchmarks/bf16_profile.py "$MODEL" --compare-blas
ROCR_VISIBLE_DEVICES=0 "$PYTHON" benchmarks/bf16_profile.py "$MODEL" --score-only
"$PYTHON" benchmarks/bf16_profile.py "$MODEL" --trace target/bf16-trace.json
ROCR_VISIBLE_DEVICES=0 "$PYTHON" benchmarks/bf16_profile.py "$MODEL" --trace target/bf16-isolated-trace.json
BDE_BENCH_NEW_TOKENS=16 cargo run --release --locked -p bde-core --example teacher_bench -- "$MODEL" "$PYTHON" rocm:0
ROCR_VISIBLE_DEVICES=0 BDE_BENCH_NEW_TOKENS=16 BDE_BENCH_MAX_BATCH=1 cargo run --release --locked -p bde-core --example teacher_bench -- "$MODEL" "$PYTHON" rocm:0
```

Raw measurements and profiler traces from this run are under `target/bf16-*`. Production inference code and model files were unchanged.

## PERF-002 — Opt-in worker device scope

Set `BDE_ROCM_DEVICE` in the environment of the command that launches BDE. Use a GPU UUID reported by `rocminfo` where available, or a ROCr ordinal. The worker applies the mask before importing PyTorch. For model settings use `device = "rocm:0"` (the local ordinal after masking) or `device = "auto"`. Keep `precision = "bfloat16"` for the reference configuration.

```sh
BDE_ROCM_DEVICE="$ROCM_GPU_UUID" bde score --id PROCESSING_ID --policy criteria.toml --model-options teacher.toml
```

The scope is opt-in and applies only to that worker process. The worker requires Linux, a ROCm PyTorch runtime, exactly one visible ROCm device, a successful compute probe, and an effective hipBLASLt preference. It rejects missing devices, incompatible model device settings, unavailable hipBLASLt, and conflicting GPU masks. Leave `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and `GPU_DEVICE_ORDINAL` unset for scoped runs. An existing `ROCR_VISIBLE_DEVICES` is allowed if it exactly matches the requested selector. Set the scope at process launch. Avoid bringing a physical ordinal from another host.

`Transformers::devices` and successful loads expose the effective scope and BLAS preference. Scoring and generation include both in scoped job provenance, so existing unscoped jobs retain their identity. The unscoped default retains its existing backend selection and inherited masks. The preference indicates the selected library, and individual unsupported operations may still fall back.

With the production setting, three warmed batch-1 requests using the PERF-001 fixture (545 input tokens, 16 greedy output tokens) measured **4.895 s / 3.27 tokens/s** unscoped and **0.692 s / 23.12 tokens/s** scoped by UUID on the reference ROCm host, a **7.07×** improvement. The scoped worker exposed one ROCm device and reported hipBLASLt and BF16. SHA-256 digests of serialized outputs, including text and token counts, matched across all six trials.

Reproduce with the PERF-001 worker benchmark, setting `BDE_BENCH_NEW_TOKENS=16` and `BDE_BENCH_MAX_BATCH=1` in both runs, and `BDE_ROCM_DEVICE="$ROCM_GPU_UUID"` only for the scoped run. Gated-delta and convolution fallbacks remain in the model.

See [PERF-003 scoped regression and runtime validation](bf16-validation.md) for the tested operating envelope.
