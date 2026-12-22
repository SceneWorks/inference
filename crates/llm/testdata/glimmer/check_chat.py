"""Verify chat_oracle.json against the original publisher resources without model execution.

Use jinja2 3.1.6 and tokenizers 0.21.4. Pass the local publisher tokenizer directory.
The small offline Rust fixture keeps original IDs and the full BPE merge dependency
closure for the tokens in these prompts. It is unsuitable for general use.
"""
import hashlib
import json
from pathlib import Path
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"publisher file did not match the pin: {path}")
    return data.decode()


def check(root):
    source = pinned(
        root / "chat_template.jinja",
        "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    )
    tokenizer = Tokenizer.from_str(pinned(
        root / "tokenizer.json",
        "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    ))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    # Preserve whitespace controls while omitting the training-only loss markers.
    template = env.from_string(
        source.replace("{%- generation %}", "{#- generation #}")
        .replace("{%- endgeneration %}", "{#- endgeneration #}")
    )
    here = Path(__file__).parent
    cases = json.loads((here / "chat_oracle.json").read_bytes())
    subset = Tokenizer.from_file(str(here / "tokenizer_subset.json"))
    for name, case in cases.items():
        text = template.render(**case["inputs"])
        if text != case["text"]:
            raise ValueError(f"{name}: text mismatch")
        for tok in [tokenizer, subset]:
            if tok.encode(text, add_special_tokens=False).ids != case["ids"]:
                raise ValueError(f"{name}: token ID mismatch")
    print(f"Verified {len(cases)} prompts against the full and reduced tokenizers.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
