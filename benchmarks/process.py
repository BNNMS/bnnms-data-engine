"""Measure BDE processing throughput, Linux peak RSS and labeled duplicate detection."""

from __future__ import annotations

import argparse
import json
import os
import random
import string
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from ingest import generate


def invoke(
    binary: Path, root: Path, args: list[str], address_space_mib: int | None = None
) -> tuple[dict[str, Any], float, float]:
    command = [str(binary), *args, "--data-dir", str(root), "--json"]
    if address_space_mib is not None:
        command = ["prlimit", f"--as={address_space_mib * 2**20}", "--", *command]
    start = time.perf_counter()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(
            command,
            stdout=stdout,
            stderr=stderr,
        ) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            elapsed = time.perf_counter() - start
            if process.returncode:
                stderr.seek(0)
                raise RuntimeError(stderr.read().decode())
        stdout.seek(0)
        return json.load(stdout), elapsed, usage.ru_maxrss / 1024


def import_fixture(binary: Path, root: Path, path: Path) -> str:
    result, _, _ = invoke(
        binary, root, ["ingest", "--local", str(path), "--dataset", path.stem]
    )
    return result["id"]


def accuracy(binary: Path, work: Path) -> list[dict[str, Any]]:
    rng = random.Random(803)
    output = []
    for label in ("exact", "case_punctuation", "word_edits", "unrelated"):
        path = work / f"{label}.jsonl"
        with path.open("w", encoding="utf-8") as destination:
            for _ in range(128):
                words = [
                    "".join(rng.choices(string.ascii_lowercase, k=7))
                    for _ in range(170)
                ]
                original = " ".join(words)
                if label == "exact":
                    variant = original
                elif label == "case_punctuation":
                    variant = original.upper() + "."
                elif label == "word_edits":
                    for position in rng.sample(range(len(words)), 3):
                        words[position] = "replacement"
                    variant = " ".join(words)
                else:
                    variant = " ".join(
                        "".join(rng.choices(string.ascii_lowercase, k=7))
                        for _ in range(170)
                    )
                for text in (original, variant):
                    destination.write(json.dumps({"text": text}) + "\n")
        root = work / label
        identifier = import_fixture(binary, root, path)
        result, _, _ = invoke(
            binary, root, ["clean", "--id", identifier, "--cpu-threads", "1"]
        )
        output.append(
            {
                "class": label,
                "pairs": 128,
                "exact": result["exact_duplicates"],
                "near": result["near_duplicates"],
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/bde"))
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--address-space-mib", type=int)
    args = parser.parse_args()
    if args.address_space_mib is not None and args.address_space_mib < 1:
        parser.error("address-space-mib must be positive")
    if args.rows < 1 or any(worker < 1 for worker in args.workers):
        parser.error("rows and workers must be positive")
    binary = args.binary.resolve()

    with tempfile.TemporaryDirectory(dir=args.work_dir) as directory:
        work = Path(directory).resolve()
        path = work / "documents.jsonl"
        generate(path, args.rows)
        size = path.stat().st_size
        runs = []
        for index, threads in enumerate(args.workers):
            root = work / f"run-{index}"
            identifier = import_fixture(binary, root, path)
            result, elapsed, rss = invoke(
                binary,
                root,
                ["clean", "--id", identifier, "--cpu-threads", str(threads)],
                args.address_space_mib,
            )
            if not result["complete"] or result["documents"] != args.rows:
                raise RuntimeError("incomplete processing job")
            runs.append(
                {
                    "threads": threads,
                    "address_space_mib": args.address_space_mib,
                    "documents": args.rows,
                    "chunks": result["chunks"],
                    "near": result["near_duplicates"],
                    "source_jsonl_bytes": size,
                    "seconds": round(elapsed, 3),
                    "documents_per_second": round(args.rows / elapsed),
                    "source_mib_per_second": round(size / elapsed / 2**20, 2),
                    "peak_rss_mib": round(rss, 2),
                }
            )
        print(
            json.dumps(
                {"throughput": runs, "accuracy": accuracy(binary, work)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
