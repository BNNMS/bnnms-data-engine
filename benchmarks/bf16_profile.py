"""Profile the unmodified local Transformers teacher on isolated synthetic inputs."""

import argparse
import functools
import json
import runpy
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def probe():
    # Probe sustained copy traffic and representative BF16 projection shapes.
    for rows in (1, 4, 8, 545):
        lhs = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
        rhs = torch.randn((9216, 2560), device="cuda", dtype=torch.bfloat16)
        torch.nn.functional.linear(lhs, rhs)
        torch.cuda.synchronize()
        t0, t1 = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        t0.record()
        for _ in range(25):
            torch.nn.functional.linear(lhs, rhs)
        t1.record()
        t1.synchronize()
        latency = t0.elapsed_time(t1) / 25
        print(
            json.dumps(
                {
                    "gemm_rows": rows,
                    "gemm_ms": latency,
                    "weight_gb_s": rhs.nbytes / latency / 1e6,
                }
            ),
            flush=True,
        )
    source = torch.empty(128 << 20, dtype=torch.bfloat16, device="cuda")
    source.fill_(1)
    dest = torch.empty_like(source)
    dest.copy_(source)
    torch.cuda.synchronize()
    t0.record()
    for _ in range(15):
        dest.copy_(source)
    t1.record()
    t1.synchronize()
    print(
        json.dumps(
            {
                "copy_read_plus_write_gb_s": 2
                * source.nbytes
                * 15
                / t0.elapsed_time(t1)
                / 1e6
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--gemm-only", action="store_true")
    parser.add_argument("--compare-blas", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.gemm_only:
        probe()
        return
    teacher = runpy.run_path(str(ROOT / "crates/bde-core/src/worker.py"))["Teacher"]()
    options = {
        "model": args.model,
        "revision": None,
        "device": "rocm:0",
        "precision": "bfloat16",
        "cpu_threads": 4,
        "max_batch": 8,
        "max_input_tokens": 2048,
        "max_padded_tokens": 8192,
        "gpu_budget_bytes": 14 << 30,
        "host_budget_bytes": 20 << 30,
    }
    print(json.dumps({"load": teacher.load(options)}), flush=True)
    model = teacher.model
    placement = Counter()
    for param in model.parameters():
        placement[f"{param.device}/{param.dtype}"] += (
            param.numel() * param.element_size()
        )
    layers = model.model.layers
    linear = [layer.linear_attn for layer in layers if hasattr(layer, "linear_attn")]
    print(
        json.dumps(
            {
                "placement": placement,
                "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "layers": len(layers),
                "linear": len(linear),
                "chunk": linear[0].chunk_gated_delta_rule.__name__,
                "recurrent": linear[0].recurrent_gated_delta_rule.__name__,
                "conv": linear[0].causal_conv1d_update.__name__,
            }
        ),
        flush=True,
    )
    prompts = [
        f"Write a brief factual description of observation {index} from a field journal. "
        + "The trail crosses moss, granite and a shallow stream. The notebook records the weather and the direction of travel. "
        * 24
        + "\nDescription:"
        for index in range(8)
    ]
    if args.score_only:
        score_prompts = [
            f"Assess whether observation {index} is coherent. Use 1 for poor, 2 for mixed, 3 for clear. "
            + "The trail crosses moss, granite and a shallow stream. The notebook records the weather. "
            * 16
            + "\nScore:"
            for index in range(4)
        ]
        for library in ("cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(library)
            selected = str(torch.backends.cuda.preferred_blas_library())
            for size in (1, 4):
                for trial in range(4):
                    start = time.perf_counter()
                    result = teacher.label_logits(
                        {"prompts": score_prompts[:size], "labels": ["1", "2", "3"]}
                    )
                    elapsed = time.perf_counter() - start
                    if result["forwards"] != 1 or any(
                        "logits" not in row for row in result["outputs"]
                    ):
                        raise RuntimeError("score fixture failed")
                    if trial:
                        print(
                            json.dumps(
                                {"blas": selected, "batch": size, "seconds": elapsed}
                            ),
                            flush=True,
                        )
        teacher.unload()
        return
    if args.compare_blas:
        config = {
            "prompts": prompts[:1],
            "max_new_tokens": 16,
            "temperature": 0,
            "top_p": 1,
        }
        for library in ("cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(library)
            teacher.generate(config)
            for _ in range(3):
                start = time.perf_counter()
                output = teacher.generate(config)
                print(
                    json.dumps(
                        {
                            "blas": library,
                            "seconds": time.perf_counter() - start,
                            "outputs": output["outputs"],
                        }
                    ),
                    flush=True,
                )
        teacher.unload()
        return
    events = []

    def before(_model, _args, kwargs):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(
            (kwargs["input_ids"].shape[-1], event, torch.cuda.Event(enable_timing=True))
        )

    def after(_model, _args, _output):
        events[-1][2].record()

    if args.trace:
        teacher.generate(
            {"prompts": prompts[:1], "max_new_tokens": 2, "temperature": 0, "top_p": 1}
        )

        def range_wrap(name, original):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                with torch.profiler.record_function(name):
                    return original(*args, **kwargs)

            return wrapped

        for layer in linear:
            for name in (
                "chunk_gated_delta_rule",
                "recurrent_gated_delta_rule",
                "causal_conv1d_update",
            ):
                setattr(layer, name, range_wrap(f"bde_{name}", getattr(layer, name)))
        model.register_forward_pre_hook(before, with_kwargs=True)
        model.register_forward_hook(after)
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with torch.profiler.profile(activities=activities) as profile:
            teacher.generate(
                {
                    "prompts": prompts[:1],
                    "max_new_tokens": 4,
                    "temperature": 0,
                    "top_p": 1,
                }
            )
        profile.export_chrome_trace(str(args.trace))
        print(
            profile.key_averages().table(sort_by="self_device_time_total", row_limit=25)
        )
        for event in profile.key_averages():
            if event.key.startswith("bde_"):
                print(
                    event.key, event.count, event.device_time_total / 1000, flush=True
                )
        teacher.unload()
        return

    for size in (1, 4, 8):
        config = {
            "prompts": prompts[:size],
            "max_new_tokens": 16,
            "temperature": 0,
            "top_p": 1,
        }
        teacher.generate(config)
        for trial in range(2):
            start = time.perf_counter()
            output = teacher.generate(config)
            print(
                json.dumps(
                    {
                        "batch": size,
                        "trial": trial,
                        "direct": time.perf_counter() - start,
                        "generated": sum(
                            x["generated_tokens"] for x in output["outputs"]
                        ),
                    }
                ),
                flush=True,
            )
        hooks = [
            model.register_forward_pre_hook(before, with_kwargs=True),
            model.register_forward_hook(after),
        ]
        teacher.generate(config)
        torch.cuda.synchronize()
        times = [start.elapsed_time(end) for _, start, end in events]
        print(
            json.dumps(
                {
                    "batch": size,
                    "tokens": events[0][0],
                    "prefill_ms": times[0],
                    "decode_ms": statistics.median(times[1:]),
                    "forwards": len(times),
                    "forward_sum_ms": sum(times),
                }
            ),
            flush=True,
        )
        for hook in hooks:
            hook.remove()
        events.clear()

    probe()
    teacher.unload()


if __name__ == "__main__":
    main()
