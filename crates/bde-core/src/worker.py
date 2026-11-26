"""Persistent JSONL worker with an optional offline Transformers backend."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

VERSION = 1
MAX_FRAME = 1024 * 1024


class BackendError(Exception):
    pass


def integer(options, name, low, high):
    value = options.get(name)
    if type(value) is not int or not low <= value <= high:
        raise BackendError("invalid_parameters")
    return value


def rss(pid):
    """Resident bytes on Linux, including the Rust parent when available."""
    try:
        with Path(f"/proc/{pid}/status").open() as status:
            return next(
                int(line.split()[1]) * 1024
                for line in status
                if line.startswith("VmRSS:")
            )
    except (OSError, StopIteration):
        return None


def host_peak():
    if sys.platform == "linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return None


def configure_rocm_scope(environment, platform):
    selector = environment.get("BDE_ROCM_DEVICE")
    if selector is None:
        return None
    if platform != "linux" or not re.fullmatch(r"GPU-[0-9a-fA-F]{16}|[0-9]+", selector):
        raise BackendError("invalid_rocm_scope")
    if (
        "HIP_VISIBLE_DEVICES" in environment
        or "CUDA_VISIBLE_DEVICES" in environment
        or "GPU_DEVICE_ORDINAL" in environment
        or environment.get("ROCR_VISIBLE_DEVICES", selector) != selector
    ):
        raise BackendError("conflicting_gpu_visibility")
    environment["ROCR_VISIBLE_DEVICES"] = selector
    return selector


def scoped_blas(torch):
    if not torch.version.hip:
        raise BackendError("rocm_scope_requires_rocm")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise BackendError("scoped_device_unavailable")
    try:
        prefer = torch.backends.cuda.preferred_blas_library
        prefer("cublaslt")
        if prefer().name == "Cublaslt":
            return "hipblaslt"
    except (AttributeError, RuntimeError, ValueError):
        pass
    raise BackendError("scoped_hipblaslt_unavailable")


class Teacher:
    def __init__(self):
        self.model = self.tokenizer = self.device = None
        self.torch = None
        self.accelerator = None
        self.settings = {}
        self.batch_hint = 0
        self.inventory = None
        self.rocm_scope = None
        self.blas_backend = None

    def runtime(self):
        if self.torch is None:
            self.rocm_scope = configure_rocm_scope(os.environ, sys.platform)
            try:
                import torch
            except (ImportError, OSError) as error:
                raise BackendError("pytorch_unavailable") from error
            if self.rocm_scope is not None:
                self.blas_backend = scoped_blas(torch)
            self.torch = torch
        return self.torch

    def devices(self, cpu_only=False):
        torch = self.runtime()
        devices = []
        gpu_kind = "rocm" if torch.version.hip else "cuda"
        for kind, runtime in (
            ("cpu", None),
            (gpu_kind, torch.cuda),
            ("xpu", getattr(torch, "xpu", None)),
        ):
            if kind != "cpu" and (
                cpu_only or runtime is None or not runtime.is_available()
            ):
                continue
            for index in range(runtime.device_count() if runtime else 1):
                name = f"{kind}:{index}" if runtime else "cpu"
                device = (
                    f"{'cuda' if kind == 'rocm' else kind}:{index}"
                    if runtime
                    else "cpu"
                )
                verified = []
                for precision in ("float32", "bfloat16", "float16"):
                    try:
                        with torch.inference_mode():
                            a = torch.ones(
                                (16, 16), dtype=getattr(torch, precision), device=device
                            )
                            if (a @ a)[0, 0].item() == 16.0:
                                verified.append(precision)
                    except (RuntimeError, TypeError, NotImplementedError):
                        continue
                if not verified:
                    continue
                total = free = None
                if runtime:
                    try:
                        free, total = runtime.mem_get_info(index)
                    except (AttributeError, RuntimeError):
                        total = runtime.get_device_properties(index).total_memory
                devices.append(
                    {
                        "id": name,
                        "torch_device": device,
                        "precisions": verified,
                        "name": runtime.get_device_name(index) if runtime else "CPU",
                        "total_bytes": total,
                        "free_bytes": free,
                    }
                )
        inventory = {
            "torch_version": str(torch.__version__),
            "hip_version": torch.version.hip,
            "devices": devices,
        }
        if self.rocm_scope is not None:
            if not any(item["id"] == "rocm:0" for item in devices):
                raise BackendError("scoped_device_unavailable")
            inventory.update(rocm_scope=self.rocm_scope, blas_backend=self.blas_backend)
        if not cpu_only:
            self.inventory = inventory
        return inventory

    def memory(self):
        accelerator = self.accelerator
        device = self.device
        return {
            "worker_rss_bytes": rss(os.getpid()),
            "worker_peak_rss_bytes": host_peak(),
            "parent_rss_bytes": rss(os.getppid()),
            "device_allocated_bytes": accelerator.memory_allocated(device)
            if accelerator
            else None,
            "device_reserved_bytes": accelerator.memory_reserved(device)
            if accelerator
            else None,
            "device_peak_allocated_bytes": accelerator.max_memory_allocated(device)
            if accelerator
            else None,
            "device_peak_reserved_bytes": accelerator.max_memory_reserved(device)
            if accelerator
            else None,
        }

    def host_guard(self, limit):
        if limit:
            worker, parent = rss(os.getpid()), rss(os.getppid())
            if worker is None or parent is None:
                raise BackendError("host_accounting_unavailable")
            if worker + parent > limit:
                raise BackendError("host_budget_exceeded")

    def load(self, options):
        if self.model is not None:
            raise BackendError("model_already_loaded")
        source = options.get("model")
        if not isinstance(source, str) or not source.strip():
            raise BackendError("invalid_parameters")
        threads = integer(options, "cpu_threads", 1, 256)
        integer(options, "max_batch", 1, 64)
        integer(options, "max_input_tokens", 1, 32768)
        integer(options, "max_padded_tokens", 1, 131072)
        budget = integer(options, "host_budget_bytes", 0, 2**63 - 1)
        gpu_budget = integer(options, "gpu_budget_bytes", 0, 2**63 - 1)
        self.host_guard(budget)
        requested = options.get("device", "auto")
        if "BDE_ROCM_DEVICE" in os.environ and requested not in ("auto", "rocm:0"):
            raise BackendError("scoped_device_requires_rocm_zero")
        torch = self.runtime()
        torch.set_num_threads(threads)
        try:
            import transformers
        except (ImportError, OSError) as error:
            raise BackendError("transformers_unavailable") from error
        if self.rocm_scope is not None:
            requested = "rocm:0"
        devices = list(
            (self.inventory or self.devices(cpu_only=requested == "cpu"))["devices"]
        )
        if requested != "auto":
            devices = [device for device in devices if device["id"] == requested]
        else:
            devices.sort(key=lambda device: device["id"] == "cpu")
        precision = options.get("precision", "auto")
        selected = next(
            (
                (device, dtype)
                for device in devices
                for dtype in (
                    ("float32", "bfloat16", "float16")
                    if device["id"] == "cpu"
                    else ("bfloat16", "float16", "float32")
                )
                if dtype in device["precisions"] and precision in ("auto", dtype)
            ),
            None,
        )
        if selected is None:
            raise BackendError("device_or_precision_unavailable")
        device, dtype = selected
        self.device = device["torch_device"]
        self.accelerator = (
            getattr(torch, self.device.split(":")[0]) if self.device != "cpu" else None
        )
        self.settings = options
        self.batch_hint = options["max_batch"]
        if gpu_budget and self.accelerator is None:
            raise BackendError("gpu_budget_requires_accelerator")
        if self.accelerator:
            if gpu_budget:
                setter = getattr(
                    self.accelerator, "set_per_process_memory_fraction", None
                )
                if setter is None or not device["total_bytes"]:
                    raise BackendError("device_budget_unavailable")
                setter(min(1.0, gpu_budget / device["total_bytes"]), self.device)
            self.accelerator.reset_peak_memory_stats(self.device)
        self.host_guard(budget)
        start = time.perf_counter()
        kwargs = {
            "local_files_only": True,
            "trust_remote_code": False,
            "revision": options.get("revision"),
        }
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(source, **kwargs)
        template_digest = self.chat_template_digest()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.pad_token_id is None:
            raise BackendError("tokenizer_missing_pad_token")
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            source,
            **kwargs,
            dtype=getattr(torch, dtype),
            use_safetensors=True,
            device_map={"": self.device},
            attn_implementation=options.get("attention"),
        ).eval()
        if self.accelerator:
            self.accelerator.synchronize(self.device)
        self.host_guard(budget)
        return {
            "device": device["id"],
            "precision": dtype,
            "transformers_version": transformers.__version__,
            "torch_version": str(torch.__version__),
            "hip_version": torch.version.hip,
            "model_type": self.model.config.model_type,
            "chat_template_sha256": template_digest,
            "rocm_scope": self.rocm_scope,
            "blas_backend": self.blas_backend,
            "revision": getattr(self.model.config, "_commit_hash", None)
            or options.get("revision"),
            "load_seconds": time.perf_counter() - start,
            "memory": self.memory(),
        }

    def unload(self):
        accelerator, device = self.accelerator, self.device
        self.model = self.tokenizer = None
        self.settings = {}
        gc.collect()
        if accelerator:
            accelerator.synchronize(device)
            accelerator.empty_cache()
            setter = getattr(accelerator, "set_per_process_memory_fraction", None)
            if setter is not None:
                setter(1.0, device)
        result = self.memory()
        self.accelerator = self.device = None
        return result

    def chat_template_digest(self):
        mode = self.settings.get("prompt_format", "raw")
        thinking = self.settings.get("enable_thinking")
        if mode == "raw" and thinking is None:
            return None
        if mode != "native_chat" or (
            thinking is not None and type(thinking) is not bool
        ):
            raise BackendError("invalid_prompt_format")
        try:
            template = self.tokenizer.get_chat_template()
            if not isinstance(template, str) or not template.strip():
                raise ValueError("missing template")
            self.chat_prompt("BDE template capability check")
        except Exception as error:
            raise BackendError("chat_template_unavailable") from error
        if thinking is not None:
            try:
                renders = [
                    self.chat_prompt(
                        "BDE template capability check", {"enable_thinking": flag}
                    )
                    for flag in (True, False)
                ]
            except Exception as error:
                raise BackendError("thinking_control_unsupported") from error
            if renders[0] == renders[1]:
                raise BackendError("thinking_control_unsupported")
        return hashlib.sha256(template.encode("utf-8")).hexdigest()

    def chat_prompt(self, prompt, template_options=None):
        if template_options is None:
            thinking = self.settings.get("enable_thinking")
            template_options = {} if thinking is None else {"enable_thinking": thinking}
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            **template_options,
        )

    def encode_generation_prompt(self, prompt):
        native_chat = self.settings.get("prompt_format") == "native_chat"
        if native_chat:
            try:
                prompt = self.chat_prompt(prompt)
            except Exception as error:
                raise BackendError("chat_template_render_failed") from error
        return self.tokenizer.encode(prompt, add_special_tokens=not native_chat)

    def format_scoring_prompt(self, prompt):
        mode = self.settings.get("prompt_format", "raw")
        if mode == "raw":
            return prompt
        if mode != "native_chat":
            raise BackendError("invalid_prompt_format")
        try:
            return self.chat_prompt(prompt)
        except Exception as error:
            raise BackendError("chat_template_render_failed") from error

    def generate_group(self, encoded, max_new, options):
        torch = self.torch
        items = self.tokenizer.pad(
            {
                "input_ids": encoded,
                "attention_mask": [[1] * len(ids) for ids in encoded],
            },
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        kwargs = {
            "max_new_tokens": max_new,
            "do_sample": options["temperature"] > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "num_beams": 1,
            "num_return_sequences": 1,
            "return_dict_in_generate": False,
            "output_scores": False,
            "output_logits": False,
            "output_attentions": False,
            "output_hidden_states": False,
        }
        if kwargs["do_sample"]:
            kwargs.update(temperature=options["temperature"], top_p=options["top_p"])
        with torch.inference_mode():
            sequences = self.model.generate(**items, **kwargs)[
                :, items.input_ids.shape[1] :
            ].tolist()
        eos = self.model.generation_config.eos_token_id
        stop = {eos} if isinstance(eos, int) else set(eos or [])
        results = []
        for ids, original in zip(sequences, encoded, strict=True):
            end = next(
                (i + 1 for i, token in enumerate(ids) if token in stop), len(ids)
            )
            results.append(
                {
                    "text": self.tokenizer.decode(ids[:end], skip_special_tokens=True),
                    "input_tokens": len(original),
                    "generated_tokens": end,
                }
            )
        return results

    def generate(self, options):
        if self.model is None:
            raise BackendError("model_not_loaded")
        inputs = options.get("prompts")
        if (
            not isinstance(inputs, list)
            or not 1 <= len(inputs) <= 64
            or any(
                not isinstance(prompt, str) or not prompt.strip() for prompt in inputs
            )
        ):
            raise BackendError("invalid_parameters")
        max_new = integer(options, "max_new_tokens", 1, 2048)
        temperature, top_p = options.get("temperature"), options.get("top_p")
        if (
            type(temperature) not in (float, int)
            or not 0 <= temperature <= 5
            or type(top_p) not in (float, int)
            or not 0 < top_p <= 1
        ):
            raise BackendError("invalid_parameters")
        budget = self.settings["host_budget_bytes"]
        self.host_guard(budget)
        start = time.perf_counter()
        if self.accelerator:
            self.accelerator.reset_peak_memory_stats(self.device)
        encoded = [self.encode_generation_prompt(prompt) for prompt in inputs]
        model_config = self.model.config.get_text_config()
        context = getattr(model_config, "max_position_embeddings", None)
        if any(
            not ids
            or len(ids) > self.settings["max_input_tokens"]
            or (context and len(ids) + max_new > context)
            for ids in encoded
        ):
            raise BackendError("input_token_limit")
        output = []
        attempts = 0
        effective = 0
        while len(output) < len(encoded):
            size = min(self.batch_hint, len(encoded) - len(output))
            while (
                size
                and max(map(len, encoded[len(output) : len(output) + size])) * size
                + max_new * size
                > self.settings["max_padded_tokens"]
            ):
                size -= 1
            if not size:
                raise BackendError("batch_token_limit")
            attempts += 1
            group = None
            try:
                group = self.generate_group(
                    encoded[len(output) : len(output) + size], max_new, options
                )
            except self.torch.OutOfMemoryError:
                pass
            if group is None:
                gc.collect()
                if self.accelerator:
                    self.accelerator.empty_cache()
                if size == 1:
                    raise BackendError("out_of_memory")
                self.batch_hint = max(1, size // 2)
                continue
            self.host_guard(budget)
            effective = max(effective, size)
            output.extend(group)
        return {
            "outputs": output,
            "seconds": time.perf_counter() - start,
            "attempts": attempts,
            "effective_batch": effective,
            "memory": self.memory(),
        }

    def label_logits(self, options):
        if self.model is None:
            raise BackendError("model_not_loaded")
        if "logits_to_keep" not in inspect.signature(self.model.forward).parameters:
            raise BackendError("last_logits_unsupported")
        prompts = options.get("prompts")
        labels = options.get("labels")
        if (
            not isinstance(prompts, list)
            or not 1 <= len(prompts) <= 32
            or any(not isinstance(prompt, str) or not prompt for prompt in prompts)
            or not isinstance(labels, list)
            or not 2 <= len(labels) <= 16
            or any(
                not isinstance(label, str) or not 1 <= len(label) <= 32
                for label in labels
            )
        ):
            raise BackendError("invalid_parameters")
        budget = self.settings["host_budget_bytes"]
        self.host_guard(budget)
        torch = self.torch
        if self.accelerator:
            self.accelerator.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        outputs = [{} for _ in prompts]
        waiting = []
        special_ids = set(self.tokenizer.all_special_ids)
        context = getattr(
            self.model.config.get_text_config(), "max_position_embeddings", None
        )
        for index, prompt in enumerate(prompts):
            try:
                prompt = self.format_scoring_prompt(prompt)
            except BackendError as error:
                outputs[index] = {"error": str(error)}
                continue
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if (
                not ids
                or len(ids) > self.settings["max_input_tokens"]
                or (context and len(ids) >= context)
            ):
                outputs[index] = {"error": "input_token_limit"}
                continue
            if len(ids) > self.settings["max_padded_tokens"]:
                outputs[index] = {"error": "batch_token_limit"}
                continue
            suffix = []
            for label in labels:
                extended = self.tokenizer.encode(
                    prompt + label, add_special_tokens=False
                )
                if (
                    len(extended) != len(ids) + 1
                    or extended[:-1] != ids
                    or extended[-1] in special_ids
                ):
                    break
                suffix.append(extended[-1])
            if len(set(suffix)) != len(labels):
                outputs[index] = {"error": "incompatible_labels"}
                continue
            waiting.append((index, ids, suffix))

        forwards = 0
        offset = 0
        while offset < len(waiting):
            size = min(self.batch_hint, len(waiting) - offset)
            while (
                max(len(row[1]) for row in waiting[offset : offset + size]) * size
                > self.settings["max_padded_tokens"]
            ):
                size -= 1
            group = waiting[offset : offset + size]
            values = None
            try:
                values = self.forward_labels(group)
            except torch.OutOfMemoryError:
                pass
            if values is None:
                gc.collect()
                if self.accelerator:
                    self.accelerator.empty_cache()
                if size == 1:
                    raise BackendError("out_of_memory")
                self.batch_hint = max(1, size // 2)
                continue
            forwards += 1
            for (index, _, _), logits in zip(group, values, strict=True):
                outputs[index] = (
                    {"logits": logits}
                    if all(math.isfinite(x) for x in logits)
                    else {"error": "nonfinite_logits"}
                )
            offset += size
            self.host_guard(budget)
        return {
            "outputs": outputs,
            "forwards": forwards,
            "seconds": time.perf_counter() - start,
            "memory": self.memory(),
        }

    def forward_labels(self, group):
        torch = self.torch
        inputs = self.tokenizer.pad(
            {
                "input_ids": [row[1] for row in group],
                "attention_mask": [[1] * len(row[1]) for row in group],
            },
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        positions = (inputs.attention_mask.cumsum(-1) - 1).clamp_min_(0)
        with torch.inference_mode():
            scores = self.model(
                **inputs,
                position_ids=positions,
                logits_to_keep=1,
                use_cache=False,
                return_dict=True,
                output_attentions=False,
                output_hidden_states=False,
            ).logits
            if scores.ndim != 3 or scores.size(1) != 1:
                raise BackendError("last_logits_unsupported")
            labels = torch.tensor([row[2] for row in group], device=scores.device)
            return scores[:, 0, :].gather(1, labels).float().tolist()


TEACHER = Teacher()


def inference_dispatch(method, params):
    if method == "infer_devices":
        return TEACHER.devices()
    if method == "infer_load":
        return TEACHER.load(params)
    if method == "infer_generate":
        return TEACHER.generate(params)
    if method == "infer_label_logits":
        return TEACHER.label_logits(params)
    if method == "infer_unload":
        return TEACHER.unload()
    if method == "infer_memory":
        return TEACHER.memory()
    raise BackendError("unsupported_method")


def dispatch(
    method: str, params: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    if method == "hello":
        versions = params.get("versions")
        if not isinstance(versions, list) or VERSION not in versions:
            return None, "unsupported_version"
        return {"version": VERSION}, None
    if method == "health":
        return {"status": "ok"}, None
    if method == "capabilities":
        return {
            "python_version": sys.version.split()[0],
            "discoverable_packages": {
                package: importlib.util.find_spec(package) is not None
                for package in ("torch", "transformers")
            },
            "verified_compute_devices": [],
            "supported_precisions": None,
            "model_compatibility": None,
        }, None
    if method == "shutdown":
        if TEACHER.model is not None:
            TEACHER.unload()
        return {}, None
    if method.startswith("infer_"):
        try:
            return inference_dispatch(method, params), None
        except BackendError as error:
            code = str(error)
        except Exception as error:  # noqa: BLE001 - boundary redacts third-party exception text
            # Backend exceptions may contain inputs or local credentials.
            torch = TEACHER.torch
            code = (
                "out_of_memory"
                if torch is not None and isinstance(error, torch.OutOfMemoryError)
                else "backend_failure"
            )
        if method == "infer_load" and code != "model_already_loaded":
            try:
                TEACHER.unload()
            except Exception:  # noqa: BLE001 - a failed cleanup invalidates the session
                sys.exit(3)
        return None, code
    return None, "unsupported_method"


def main() -> int:
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    negotiated = False
    while line := sys.stdin.buffer.readline(MAX_FRAME + 1):
        if len(line) > MAX_FRAME or not line.endswith(b"\n"):
            return 2
        try:
            request = json.loads(line)
            request_id = request["id"]
            method = request["method"]
            params = request["params"]
            if type(request_id) is not int or request_id < 1:
                return 2
            if not isinstance(method, str) or not isinstance(params, dict):
                return 2
            if method == "hello":
                result, error = dispatch(method, params)
                negotiated = error is None
            elif negotiated and request.get("version") == VERSION:
                result, error = dispatch(method, params)
            else:
                result, error = None, "unsupported_version"
        except (ValueError, KeyError, TypeError):
            # Malformed envelopes cannot be safely correlated.
            return 2
        response = {"id": request_id, "version": VERSION}
        if error is None:
            response["result"] = result
        else:
            response["error"] = {"code": error}
        encoded = json.dumps(response, ensure_ascii=True)
        if len(encoded) + 1 > MAX_FRAME:
            encoded = json.dumps(
                {
                    "id": request_id,
                    "version": VERSION,
                    "error": {"code": "response_too_large"},
                }
            )
        print(encoded, file=protocol, flush=True)
        if method == "shutdown" and error is None:
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
