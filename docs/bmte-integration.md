# BDE export handoff to BMTE

This contract covers the BDE v1 bundle and the adapter boundary. It is based on read-only inspection of the BMTE checkout at `f645156e4587bcef677fbec3376094568d65e23b`.

## BDE provides

A completed JSONL or Parquet bundle contains `manifest.json`, `files.jsonl`, and the listed data files. Use `bde check-export --output DIR` before consuming it. The manifest identifies the finalized corpus, selection plan, source provenance and schema. Records carry corpus order, stable IDs, source and row locators, content hashes, and verification status. Original chunks have text and a parent `document_id`. Synthetic rows have structured payloads and grounded or independent origin metadata.

## Observed BMTE inputs

- `BerryTokenDataset::preprocess` in `src/berry_dataset.rs` recursively reads UTF-8 `.txt` documents. Its tokenizer metadata binds the corpus fingerprint, split seed, and validation fraction. The training dataset loader consumes BMTE's token streams and `dataset.json`.
- The documented FineWeb path in `docs/berry-0.2-fineweb-data-pipeline.md` reads local FineWeb Parquet for ingestion. Its `split` step parses each row as `FineWebDocument` in `src/berry_fineweb.rs`, requiring `id`, `text`, `metadata`, and FineWeb provenance with dataset ID, revision, configuration, repository path, and row index. It assigns splits by document ID. Those fields and semantics differ from the BDE bundle. The FineWeb Parquet reader is likewise tied to its documented input schema.

## Integration blocker

Neither inspected path accepts a BDE bundle directly. Integration requires an agreed adapter or a documented BMTE generic reader. The maintainer needs to choose the target interface, document and split grouping rules for chunks from one source document, and an explicit mapping or exclusion policy for synthetic records. The adapter must preserve lineage and allow BMTE to produce its own tokenizer fingerprints and token dataset. BDE supplies parent document IDs and leaves those decisions to the integration contract. FineWeb-specific provenance should only describe actual FineWeb source data.

BMTE compatibility remains unvalidated until an agreed adapter is tested end to end. The generic BDE export is usable independently.
