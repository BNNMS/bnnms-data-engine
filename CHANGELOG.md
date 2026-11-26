# Changelog

## 0.1.1

- Added optional native chat formatting and template-supported thinking control for Transformers generation.
- Recorded formatting options and the native template digest in job provenance. Default raw completion keeps existing job identities.
- Added opt-in, bounded previews of malformed generation responses and duplicate-key rejection throughout JSON payloads.
- Explicitly release the remote staging lock when staging ends, even if a concurrent fork briefly retains a descriptor.

## 0.1.0

- Initial Linux CLI source release, with JSONL ingestion, dataset processing, optional local inference, corpus verification and composition, and JSONL and Parquet exports.
