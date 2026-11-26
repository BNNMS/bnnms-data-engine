"""Measure end-to-end local JSONL ingestion on Linux."""

from __future__ import annotations

import argparse
import json
import random
import resource
import subprocess
import tempfile
import time
from pathlib import Path

VOCABULARY = [
    "dataset",
    "document",
    "field",
    "source",
    "river",
    "garden",
    "alpine",
    "archive",
    "procedure",
    "measure",
    "clarity",
    "observation",
    "context",
    "pipeline",
    "preserve",
    "reproducible",
    "training",
    "words",
    "sentence",
    "detail",
    "landscape",
    "report",
    "historical",
    "record",
]


def generate(path: Path, count: int) -> None:
    rng = random.Random(227)
    with path.open("w", encoding="utf-8") as output:
        for index in range(count):
            text = " ".join(rng.choices(VOCABULARY, k=rng.randrange(80, 440)))
            record = {"id": index, "text": text, "section": index % 19}
            output.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/bde"))
    parser.add_argument("--rows", type=int, default=262144)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--address-space-mib", type=int)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")

    command = [str(args.binary.resolve())]
    if args.address_space_mib is not None:
        if args.address_space_mib < 1:
            parser.error("--address-space-mib must be positive")
        command = ["prlimit", f"--as={args.address_space_mib * 2**20}", "--", *command]

    with tempfile.TemporaryDirectory(dir=args.work_dir) as directory:
        work = Path(directory).resolve()
        source = work / "documents.jsonl"
        generate(source, args.rows)
        start = time.perf_counter()
        result = subprocess.run(
            [
                *command,
                "ingest",
                "--local",
                str(source),
                "--dataset",
                "synthetic-benchmark",
                "--json",
                "--data-dir",
                str(work / "store"),
            ],
            cwd=work,
            capture_output=True,
            check=True,
        )
        elapsed = time.perf_counter() - start
        peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        report = json.loads(result.stdout)
        if not report["complete"] or report["rows"] != args.rows:
            raise RuntimeError("incomplete benchmark import")
        size = source.stat().st_size
        shard_bytes = sum(
            path.stat().st_size
            for path in (work / "store" / report["id"]).glob("*.parquet")
        )
        print(
            json.dumps(
                {
                    "rows": args.rows,
                    "address_space_mib": args.address_space_mib,
                    "source_bytes": size,
                    "seconds": round(elapsed, 3),
                    "rows_per_second": round(args.rows / elapsed),
                    "source_mib_per_second": round(size / elapsed / 2**20, 2),
                    "peak_rss_mib": round(peak_rss / 1024, 2),
                    "shards": report["shards"],
                    "parquet_bytes": shard_bytes,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
