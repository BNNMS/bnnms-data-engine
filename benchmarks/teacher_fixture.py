"""Create a small deterministic local GPT-2 fixture without downloading a model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--structured-output", action="store_true")
    options = parser.parse_args()
    torch.manual_seed(42)
    words = [
        "[PAD]",
        "[EOS]",
        "[UNK]",
        "The",
        "trail",
        "crosses",
        "moss",
        "granite",
        "and",
        "a",
        "shallow",
        "stream",
        ".",
    ]
    if options.structured_output:
        words.append('{"text":"An isolated synthetic fixture."}')
    tokenizer = Tokenizer(
        WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    ).save_pretrained(options.directory)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(words),
            n_positions=2048,
            n_embd=64,
            n_layer=2,
            n_head=4,
            bos_token_id=1,
            eos_token_id=1,
            pad_token_id=0,
        )
    )
    if options.structured_output:
        # One allowed next token makes the release fixture deterministic.
        model.generation_config.suppress_tokens = list(range(len(words) - 1))
    model.save_pretrained(options.directory)


if __name__ == "__main__":
    main()
