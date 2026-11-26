"""Run the installed BDE CLI on isolated, non-training fixtures."""

import argparse
import json
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rows", type=int, default=1024)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    binary = args.binary.absolute()
    python = args.python.absolute()
    checkpoint = args.checkpoint.absolute()
    timings = {}
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)

        def invoke(label, *command):
            start = time.perf_counter()
            result = subprocess.run(
                [binary, *command, "--json"],
                cwd=root,
                env=environment,
                capture_output=True,
                check=False,
            )
            timings[label] = time.perf_counter() - start
            if result.returncode:
                raise RuntimeError(result.stderr.decode())
            return json.loads(result.stdout)

        def policy(name, content):
            (root / name).write_text(content, encoding="utf-8")
            return name

        with (root / "fixture.jsonl").open("w", encoding="utf-8") as fixture:
            for index in range(args.rows):
                fixture.write(
                    json.dumps(
                        {
                            "id": str(index),
                            "text": f"The trail crosses moss and granite. Fictional observation {index}.",
                        }
                    )
                    + "\n"
                )

        invoke("init", "init")
        worker = ("--python", python, "--worker-timeout-ms", "120000")
        invoke("doctor", "doctor", *worker)
        model = policy(
            "teacher.toml",
            f'model = {json.dumps(str(checkpoint))}\nrevision = "structured-fixture-v1"\ndevice = "cpu"\ncpu_threads = 2\nmax_batch = 16\n',
        )
        imported = invoke(
            "ingest",
            "ingest",
            "--local",
            "fixture.jsonl",
            "--dataset",
            "release_fixture",
        )
        clean = policy("clean.toml", "near_distance = 0\n")
        processed = invoke(
            "clean",
            "clean",
            "--id",
            imported["id"],
            "--policy",
            clean,
            "--cpu-threads",
            "2",
        )
        assert processed["chunks"] == args.rows
        criteria = policy(
            "criteria.toml",
            '[[criteria]]\nid = "clarity"\ninstruction = "Use granite for unclear or moss for clear."\nlabels = [{text = " granite", value = 1.0}, {text = " moss", value = 5.0}]\n',
        )
        scored = invoke(
            "score",
            "score",
            "--id",
            processed["id"],
            "--policy",
            criteria,
            "--model-options",
            model,
            "--batch-size",
            "16",
            *worker,
        )
        assert scored["scored"] == args.rows and scored["errors"] == 0
        sources = []
        for mode, source in (
            (
                "grounded",
                f'processing_id = "{processed["id"]}"\ninstruction = "Write a fictional marker."\n',
            ),
            (
                "independent",
                '[[source.tasks]]\nid = "fixture"\ninstruction = "Write a fictional marker."\ncount = 128\n',
            ),
        ):
            plan = policy(
                f"{mode}.toml",
                f'run = "{mode}"\n[fields]\ntext = "string"\n[parameters]\nbatch_size = 16\nmax_new_tokens = 1\n[source]\nmode = "{mode}"\n{source}',
            )
            generated = invoke(
                mode, "generate", "--policy", plan, "--model-options", model, *worker
            )
            assert (
                generated["produced"] == (args.rows if mode == "grounded" else 128)
                and generated["errors"] == 0
            )
            sources.append(("synthetic", generated["id"]))
        sources.insert(0, ("chunks", processed["id"]))
        composition = 'name = "release_fixture"\n'
        for index, (kind, identifier) in enumerate(sources):
            verification = policy(
                f"verify-{index}.toml",
                f'exact_duplicates = false\n[source]\nkind = "{kind}"\nid = "{identifier}"\n',
            )
            checked = invoke(f"verify_{index}", "verify", "--policy", verification)
            assert checked["complete"]
            composition += f'[[sources]]\nverification = "{checked["id"]}"\n'
            if kind == "chunks":
                composition += f'evaluation = "{scored["id"]}"\n[sources.selection.minimums]\nclarity = 1.0\n'
            composition += f'[sources.source]\nkind = "{kind}"\nid = "{identifier}"\n'
        composed = invoke(
            "compose", "compose", "--policy", policy("corpus.toml", composition)
        )
        version = composed["version"]
        total = args.rows * 2 + 128
        assert (
            invoke("audit", "audit", "--corpus-id", version)["statistics"]["selected"]
            == total
        )
        sizes = {}
        for fmt in ("jsonl", "parquet"):
            out = f"export-{fmt}"
            bundle = invoke(
                f"export_{fmt}",
                "export",
                "--corpus-id",
                version,
                "--format",
                fmt,
                "--output",
                out,
            )
            assert (
                bundle["rows"] == total
                and invoke(f"check_{fmt}", "check-export", "--output", out) == bundle
            )
            sizes[fmt] = bundle["data_bytes"]
        with (root / "export-jsonl/data/records.jsonl").open(encoding="utf-8") as data:
            count = 0
            for count, line in enumerate(data, 1):
                row = json.loads(line)
                assert row["ordinal"] == count - 1 and row["corpus_version"] == version
                if count <= args.rows:
                    assert row["document_id"] and row["text"] and not row["synthetic"]
                else:
                    assert (
                        row["payload"]["text"] == "An isolated synthetic fixture."
                        and row["synthetic"]
                    )
            assert count == total
        pipeline = sum(
            value for key, value in timings.items() if key not in {"init", "doctor"}
        )
        print(
            json.dumps(
                {
                    "original_rows": args.rows,
                    "exported_rows": total,
                    "pipeline_seconds": pipeline,
                    "export_bytes": sizes,
                    "peak_child_rss_mib": resource.getrusage(
                        resource.RUSAGE_CHILDREN
                    ).ru_maxrss
                    / 1024,
                    "stage_seconds": timings,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
