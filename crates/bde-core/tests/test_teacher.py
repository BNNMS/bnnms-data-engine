"""CPU-only worker policy tests with a synthetic allocator failure."""

from __future__ import annotations

import runpy
import unittest
from contextlib import nullcontext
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


class ScoringTokenizer:
    all_special_ids = (999,)

    def __init__(self, *, merge_native_label: bool = False):
        self.calls = []
        self.messages = []
        self.merge_native_label = merge_native_label

    def encode(self, prompt: str, *, add_special_tokens: bool) -> list[int]:
        self.calls.append((prompt, add_special_tokens))
        ids = [ord(character) for character in prompt]
        if self.merge_native_label and prompt.startswith("<user>") and prompt.endswith("1"):
            return ids[:-2] + [ids[-2] + ids[-1]]
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
        enable_thinking: bool | None = None,
    ) -> str:
        self.messages.append((messages, add_generation_prompt, tokenize, enable_thinking))
        assert add_generation_prompt and not tokenize
        return f"<user>{messages[0]['content']}<assistant>"


def scoring_teacher(tokenizer: ScoringTokenizer, **settings: object):
    teacher = Teacher()
    teacher.settings = {
        "prompt_format": "raw",
        "max_input_tokens": 1000,
        "max_padded_tokens": 4000,
        "host_budget_bytes": 0,
        **settings,
    }

    def model_forward(*, logits_to_keep: int | None = None):
        return logits_to_keep

    teacher.model = SimpleNamespace(
        forward=model_forward,
        config=SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(max_position_embeddings=2000)
        ),
    )
    teacher.tokenizer = tokenizer
    teacher.torch = SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemory, inference_mode=nullcontext
    )
    teacher.batch_hint = 8
    teacher.host_guard = lambda _budget: None
    teacher.memory = dict
    teacher.forward_labels = lambda group: [[1.0, 2.0, 3.0] for _row in group]
    return teacher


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

    def test_label_scoring_preserves_raw_prompt_and_uses_native_user_turn(self) -> None:
        prompt = "criterion prompt ending Score:"
        labels = ["1", "2", "3"]
        raw_tokenizer = ScoringTokenizer()
        raw = scoring_teacher(raw_tokenizer)
        raw_result = raw.label_logits({"prompts": [prompt], "labels": labels})
        self.assertEqual(raw_result["outputs"], [{"logits": [1.0, 2.0, 3.0]}])
        self.assertTrue(all(not special for _text, special in raw_tokenizer.calls))
        self.assertTrue(all(text.startswith(prompt) for text, _special in raw_tokenizer.calls))
        self.assertEqual(raw_tokenizer.messages, [])

        chat_tokenizer = ScoringTokenizer()
        chat = scoring_teacher(
            chat_tokenizer, prompt_format="native_chat", enable_thinking=False
        )
        chat_result = chat.label_logits({"prompts": [prompt], "labels": labels})
        self.assertEqual(chat_result["outputs"], [{"logits": [1.0, 2.0, 3.0]}])
        self.assertEqual(len(chat_tokenizer.messages), 1)
        messages, generation_prompt, tokenize, thinking = chat_tokenizer.messages[0]
        self.assertEqual(messages, [{"role": "user", "content": prompt}])
        self.assertTrue(generation_prompt)
        self.assertFalse(tokenize)
        self.assertFalse(thinking)
        self.assertTrue(chat_tokenizer.calls[0][0].startswith("<user>" + prompt))
        self.assertTrue(all(not special for _text, special in chat_tokenizer.calls))

    def test_label_boundary_is_checked_after_native_template_rendering(self) -> None:
        tokenizer = ScoringTokenizer(merge_native_label=True)
        teacher = scoring_teacher(tokenizer, prompt_format="native_chat")
        result = teacher.label_logits(
            {"prompts": ["fixture prompt"], "labels": ["1", "2", "3"]}
        )
        self.assertEqual(result["outputs"], [{"error": "incompatible_labels"}])
        self.assertEqual(tokenizer.messages[0][0][0]["role"], "user")

    def test_native_scoring_token_limit_applies_after_template_rendering(self) -> None:
        tokenizer = ScoringTokenizer()
        teacher = scoring_teacher(
            tokenizer, prompt_format="native_chat", max_input_tokens=8
        )
        result = teacher.label_logits(
            {"prompts": ["short"], "labels": ["1", "2", "3"]}
        )
        self.assertEqual(result["outputs"], [{"error": "input_token_limit"}])
        self.assertEqual(tokenizer.messages[0][0][0]["role"], "user")

    def test_scoring_format_errors_are_explicit(self) -> None:
        raw_with_thinking = scoring_teacher(
            ScoringTokenizer(), enable_thinking=False
        )
        with self.assertRaisesRegex(BackendError, "invalid_prompt_format"):
            raw_with_thinking.chat_template_digest()
        chat = scoring_teacher(ScoringTokenizer(), prompt_format="other")
        self.assertEqual(
            chat.label_logits({"prompts": ["fixture"], "labels": ["1", "2"]})[
                "outputs"
            ],
            [{"error": "invalid_prompt_format"}],
        )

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
