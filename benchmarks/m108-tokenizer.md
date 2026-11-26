# M108 tokenizer parity and benchmark

The Python driver executes the reference codec definitions directly from the
reference source, without importing training code or loading a model. It
generates 519 fixed and seeded synthetic strings. The Rust example compares
every token ID, the decoded text, and decoding with BOS, PAD, and UNK. After
parity verification it times repeated encoding on one thread. Linux peak
process RSS includes the tokenizer, all fixture data, and benchmark overhead.

Run from the BDE repository root with CPython 3.14 and a local reference-codec
checkout containing `src/bnnms_modular_training/language.py` and the M108
tokenizer artifact. This checkout is needed only to regenerate parity vectors;
the BDE runtime and installed CLI do not depend on it.

```sh
reference="$M108_REFERENCE_CHECKOUT"
python benchmarks/m108_reference.py "$reference" > /tmp/bde-m108-vectors.json
cargo run --release --locked -p bde-core --example tokenizer_bench -- \
  "$reference/runs/milestone-108/data/tokenizer.json" /tmp/bde-m108-vectors.json 2000
```

The tested artifact has 765 merges and SHA-256
`e8a522eeb3f5da943d9b57bbded0b49afcb1451e16568abe008f231c35370f3e`.
The throughput measurement covers tokenizer encoding on short synthetic inputs.

On Linux with a Ryzen 7 7800X3D, the release build encoded 147,442,000 input
bytes and emitted 140,262,000 tokens in 4.579 s over 2,000 rounds. This
measured 30.71 MiB/s and 30.63 million tokens/s. Linux reported 3,796 KiB
peak process RSS. This run measures codec throughput, excluding BDE ingestion,
normalization, chunking, and Parquet writes.
