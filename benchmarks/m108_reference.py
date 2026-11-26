"""Generate synthetic parity vectors from the reference codec without loading PyTorch."""
import ast
import json
import random
import re
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

root = Path(sys.argv[1])
source = root / "src/bnnms_modular_training/language.py"
tree = ast.parse(source.read_text())
tree.body = [
    node for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    and node.name in {"pieces", "merge", "Codec"}
]
scope = {"re": re, "dataclass": dataclass, "pairwise": pairwise, "BOS": 0, "PAD": 1, "UNK": 2}
# Only the named reference codec definitions are selected above; the whole module is not imported.
exec(compile(tree, str(source), "exec"), scope)  # noqa: S102
artifact = root / "runs/milestone-108/data/tokenizer.json"
codec = scope["Codec"](**json.loads(artifact.read_text()))

fixtures = [
    "", "\x00\x1cª²_中 café Cafe\u0301 😀 👩\u200d🔬",
    "a\t\r\n  \x85\u00a0\u2003\x1f\ufeffb",
    "Wait...what?! [BOS] <pad> :: ((()))",
    "Observatory notes: 27 moons, 3 telescopes, and a café.\n",
    "天地玄黃宇宙洪荒 — اختبار — नमस्ते — Ελληνικά",
    "".join(map(chr, range(256))),
]
rng = random.Random(108)
for _ in range(512):
    fixtures.append("".join(rng.choices(
        "etaoinsrhlduwmcfygpbvkjxqzETAOIN0123_  \r\n\x1c?.😀²é中\u0301",
        k=rng.randrange(256),
    )))
vectors = []
for text in fixtures:
    ids = codec.encode(text)
    assert codec.decode(ids) == text
    vectors.append((text, ids, codec.decode([0, 1, 2, *ids, 1])))
print(json.dumps(vectors))
