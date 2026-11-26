"""CPU-only worker policy tests with a synthetic allocator failure."""

from __future__ import annotations

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

MODULE = runpy.run_path(str(Path(__file__).parent.parent / "src" / "worker.py"))
Teacher = MODULE["Teacher"]
BackendError = MODULE["BackendError"]


class FakeOutOfMemory(Exception):
    pass


class Tokenizer:
    def encode(self, prompt: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens
        return list(map(int, prompt.split()))


class TeacherTest(unittest.TestCase):
    def test_rocm_scope_preserves_default_and_rejects_conflicts(self) -> None:
        configure = MODULE["configure_rocm_scope"]
        unchanged = {"CUDA_VISIBLE_DEVICES": ""}
        self.assertIsNone(configure(unchanged, "win32"))
        self.assertEqual(unchanged, {"CUDA_VISIBLE_DEVICES": ""})
        selector = "GPU-0123456789abcdef"
        scoped = {"BDE_ROCM_DEVICE": selector}
        self.assertEqual(configure(scoped, "linux"), selector)
        self.assertEqual(scoped["ROCR_VISIBLE_DEVICES"], selector)
        with self.assertRaisesRegex(BackendError, "invalid_rocm_scope"):
            configure({"BDE_ROCM_DEVICE": "1,2"}, "linux")
        with self.assertRaisesRegex(BackendError, "invalid_rocm_scope"):
            configure({"BDE_ROCM_DEVICE": "1"}, "win32")
        with self.assertRaisesRegex(BackendError, "conflicting_gpu_visibility"):
            configure(
                {"BDE_ROCM_DEVICE": selector, "HIP_VISIBLE_DEVICES": "0"}, "linux"
            )

    def test_scoped_blas_requires_one_verified_runtime_device_and_lt(self) -> None:
        select = MODULE["scoped_blas"]
        runtime = SimpleNamespace(version=SimpleNamespace(hip=None))
        with self.assertRaisesRegex(BackendError, "rocm_scope_requires_rocm"):
            select(runtime)
        runtime.version.hip = "fixture"
        runtime.cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 0
        )
        with self.assertRaisesRegex(BackendError, "scoped_device_unavailable"):
            select(runtime)
        runtime.cuda.device_count = lambda: 2
        with self.assertRaisesRegex(BackendError, "scoped_device_unavailable"):
            select(runtime)
        runtime.cuda.device_count = lambda: 1
        runtime.backends = SimpleNamespace(
            cuda=SimpleNamespace(
                preferred_blas_library=lambda *_: SimpleNamespace(name="Cublas")
            )
        )
        with self.assertRaisesRegex(BackendError, "scoped_hipblaslt_unavailable"):
            select(runtime)
        runtime.backends.cuda.preferred_blas_library = lambda *_: SimpleNamespace(
            name="Cublaslt"
        )
        self.assertEqual(select(runtime), "hipblaslt")

    def test_oom_reduces_batch_and_preserves_order(self) -> None:
        teacher = Teacher()
        config = SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(max_position_embeddings=64)
        )
        teacher.model = SimpleNamespace(config=config)
        teacher.tokenizer = Tokenizer()
        teacher.torch = SimpleNamespace(OutOfMemoryError=FakeOutOfMemory)
        teacher.settings = {
            "max_input_tokens": 10,
            "max_padded_tokens": 40,
            "host_budget_bytes": 0,
        }
        teacher.batch_hint = 4
        groups = []

        def generate(encoded: list[list[int]], *_args: object) -> list[int]:
            groups.append(len(encoded))
            if len(encoded) > 2:
                raise FakeOutOfMemory
            return [row[0] for row in encoded]

        teacher.generate_group = generate
        request = {
            "prompts": ["1", "2 3", "4", "5"],
            "max_new_tokens": 2,
            "temperature": 0,
            "top_p": 1,
        }
        result = teacher.generate(request)
        self.assertEqual(groups, [4, 2, 2])
        self.assertEqual(result["outputs"], [1, 2, 4, 5])
        self.assertEqual(result["effective_batch"], 2)
        self.assertEqual(teacher.generate(request)["attempts"], 2)
        teacher.settings["max_padded_tokens"] = 1
        with self.assertRaisesRegex(BackendError, "batch_token_limit"):
            teacher.generate(request)

    def test_native_chat_formats_once_and_checks_formatted_token_limits(self) -> None:
        teacher = Teacher()
        teacher.settings = {
            "prompt_format": "native_chat",
            "enable_thinking": False,
            "host_budget_bytes": 0,
            "max_input_tokens": 3,
            "max_padded_tokens": 20,
        }
        teacher.model = SimpleNamespace(
            config=SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(max_position_embeddings=16)
            )
        )
        teacher.batch_hint = 1
        teacher.tokenizer = SimpleNamespace(
            get_chat_template=lambda: "fixture template",
            apply_chat_template=lambda messages, *, add_generation_prompt, tokenize, enable_thinking: (
                "1 " + messages[0]["content"] + (" 2" if enable_thinking else " 3")
                if add_generation_prompt and not tokenize
                else ""
            ),
            encode=lambda prompt, *, add_special_tokens: (
                ([0] if add_special_tokens else []) + list(map(int, prompt.split()))
            ),
        )
        self.assertEqual(len(teacher.chat_template_digest()), 64)
        teacher.generate_group = lambda encoded, *_: [len(ids) for ids in encoded]
        request = {"prompts": ["7"], "max_new_tokens": 2, "temperature": 0, "top_p": 1}
        self.assertEqual(teacher.encode_generation_prompt("7"), [1, 7, 3])
        self.assertEqual(teacher.generate(request)["outputs"], [3])
        teacher.settings["max_input_tokens"] = 2
        with self.assertRaisesRegex(BackendError, "input_token_limit"):
            teacher.generate(request)
        teacher.tokenizer.apply_chat_template = lambda *args, **kwargs: "1"
        with self.assertRaisesRegex(BackendError, "thinking_control_unsupported"):
            teacher.chat_template_digest()
        teacher.tokenizer.get_chat_template = lambda: None
        with self.assertRaisesRegex(BackendError, "chat_template_unavailable"):
            teacher.chat_template_digest()
        teacher.settings = {}
        self.assertIsNone(teacher.chat_template_digest())
        self.assertEqual(teacher.encode_generation_prompt("7"), [0, 7])

    def test_host_budget_refuses_load_before_runtime_initialization(self) -> None:
        teacher = Teacher()

        def reject_budget(_limit: int) -> None:
            raise BackendError("host_budget_exceeded")

        teacher.host_guard = reject_budget
        options = {
            "model": "local",
            "cpu_threads": 1,
            "max_batch": 1,
            "max_input_tokens": 8,
            "max_padded_tokens": 16,
            "host_budget_bytes": 1,
            "gpu_budget_bytes": 0,
        }
        with self.assertRaisesRegex(BackendError, "host_budget_exceeded"):
            teacher.load(options)
        self.assertIsNone(teacher.torch)


if __name__ == "__main__":
    unittest.main()
