# Native chat on the reference ROCm GPU

Run from the repository root on Linux with the pinned Qwen3.5-4B snapshot in
`target/teacher-model` and a working ROCm PyTorch and Transformers environment.
Set `PYTHON` to the absolute path of that environment's interpreter and
`ROCM_GPU_UUID` to the RX 9070 XT GPU UUID reported by `rocminfo`.
See [BF16 validation](bf16-validation.md) for the tested runtime and hardware.

```sh
cargo build --release --locked
mkdir -p target/native-chat-smoke
cat > target/native-chat-smoke/model.toml <<EOF_MODEL
model = "$PWD/target/teacher-model"
revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
device = "rocm:0"
precision = "bfloat16"
cpu_threads = 4
max_batch = 4
gpu_budget_bytes = 15032385536
prompt_format = "native_chat"
enable_thinking = false
EOF_MODEL
cat > target/native-chat-smoke/policy.toml <<'EOF_POLICY'
run = "fictional_smoke"
[fields]
summary = "string"
tags = "array"
[parameters]
batch_size = 4
max_new_tokens = 128
temperature = 0.0
top_p = 0.95
[source]
mode = "independent"
[[source.tasks]]
id = "fictional_field_note"
instruction = "Write a short fictional field note and list two descriptive tags."
count = 4
EOF_POLICY

unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
BDE_ROCM_DEVICE="$ROCM_GPU_UUID" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  target/release/bde generate --policy target/native-chat-smoke/policy.toml \
  --model-options target/native-chat-smoke/model.toml --python "$PYTHON" \
  --worker-timeout-ms 180000 --data-dir target/native-chat-smoke/store --json
```

Expect `produced = 4`, `errors = 0` and `complete = true` in the job summary.
Inspect its records with the returned job ID:

```sh
target/release/bde inspect --generation-id JOB_ID --records \
  --data-dir target/native-chat-smoke/store
```

A completed job is reused on subsequent runs with the same settings. Use a fresh
data directory to rerun inference. Greedy decoding reduces variability but does
not guarantee JSON or schema compliance on other instructions or checkpoints.
