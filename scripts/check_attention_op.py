#!/usr/bin/env python3
"""SW-6986 / DEC-6 / TOOL-4 structural guard: all production attention routes through `AttentionOp`.

Every production MLX and Candle attention call across `crates/media/**`, `crates/llm/**`, and
`crates/layers/**` must route through the single canonical backend operator:

- MLX:    `crates/layers/mlx-layers/src/attention.rs` (`AttentionOp`)
- Candle: `crates/layers/candle-layers/src/attention.rs` (`AttentionOp`)

This is a pure source scan (no build, no GPU). Comments, string/char literals, `vendor/`,
`tests/`, `examples/`, `benches/`, `tests.rs` / `*_tests.rs` files, and `#[cfg(test)]` /
`#[cfg(all(..., test, ...))]` items are masked out before scanning so tests and documentation
never false-positive.

Five classes of regressions are rejected:
1. `mlx-raw-sdpa`: raw `scaled_dot_product_attention(` or `ScaledDotProductAttentionMask` outside
   `crates/layers/mlx-layers/src/attention.rs`.
2. `candle-raw-sdpa`: raw calls or `use`-imports of `candle_nn::ops::sdpa` / `ops::sdpa`,
   `candle_flash_attn::flash_attn*`, `sol_attention::sol_attention`,
   `sage_attention::sage_attention`, or `decode_attention` outside
   `crates/layers/candle-layers/src/attention.rs`.
3. `manual-sdpa`: hand-rolled `QK^T -> softmax -> @ V` attention (`matmul`/`matmul_device` both
   before and after a non-callback `softmax_axis(` / `softmax_last_dim(` / `ops::softmax(` /
   bare `softmax(` call inside the same production function) outside the two canonical
   `AttentionOp` files and the explicit, staleness-checked allowlist below.
4. `private-nag`: a private copy of Normalized Attention Guidance (SW-7516). A family declares its
   rows with `gen_core::nag::NagLayout`; only the two `nag.rs` files beside the `AttentionOp` files
   split the branches and reduce them. Rules 1-3 still apply to those two files, and this rule
   applies to the `AttentionOp` files. A copy has to read `phi` out of the resolved `NagConfig`,
   so that read is refused even when no NAG name is reused.
5. `private-pag`: a private Perturbed-Attention Guidance row split (SW-F405). A family declares
   its perturbed rows with `AttnPerturbation::PagPrefix` / `PagSpan`, and only the `AttentionOp`
   files partition the rows (`attend_with_kernel` takes the family's own kernel for the attended
   rows). Outside those two files a production function may not concatenate (`Tensor::cat`,
   `concatenate_axis`, `concatenate`) an attention output with sliced value rows, nor, when the
   function concerns PAG (an identifier with a `pag` / `perturb*` word), two attention outputs.
   Attention outputs and value-row slices are traced through `let` bindings, with a rebinding
   replacing the name's origin.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MLX_OWNER = "crates/layers/mlx-layers/src/attention.rs"
CANDLE_OWNER = "crates/layers/candle-layers/src/attention.rs"
CANONICAL_OWNERS = frozenset({MLX_OWNER, CANDLE_OWNER})

# The only production code that may split NAG branches and reduce them.
NAG_OWNERS = frozenset(
    {
        "crates/layers/candle-layers/src/nag.rs",
        "crates/layers/mlx-layers/src/nag.rs",
    }
)
# Records the applied controls in the execution receipt, so it may read `phi`. Not otherwise exempt.
NAG_RECEIPT = "crates/media/mlx-gen/src/nag.rs"
NAG_CONTRACT = "crates/contracts/gen-core/src/nag.rs"

SCAN_SUBTREES = ("crates/media", "crates/llm", "crates/layers")
IGNORED_DIR_PARTS = frozenset({"vendor", "tests", "examples", "benches", "target", ".git"})

# Training autograd `CustomOp3` backward recompute kernel: computes detached QK^T/PV tiles inside
# `CustomOp3::bwd` without retaining a BHSS tape (SW-F369).
MANUAL_SDPA_FILE_ALLOWLIST: dict[str, str] = {
    "crates/media/candle-gen/candle-gen/src/reference_training_attention.rs": (
        "Candle training CustomOp3 backward recompute kernel (SW-F369)"
    ),
}

# Narrow, staleness-checked function-level exceptions for non-AttentionOp manual attention.
MANUAL_SDPA_FN_ALLOWLIST: dict[tuple[str, str], str] = {
    ("crates/media/gen-cv/src/person.rs", "attention"): (
        "YOLO11 C2PSA CPU-stream matmul_device(&cpu) attention with kd=32 != hd=64 (sc-3734)"
    ),
}

RAW_STRING = re.compile(r"(?:b|c)?r(#{0,255})\"")
CHAR_LITERAL = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'\n])'")
CFG_TEST = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(?:test\s*|all\s*\([^)]*\btest\b[^)]*\)\s*)\)\s*\]"
)
FN_DECL = re.compile(r"\bfn\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*[<(]")

# MLX raw SDPA tokens.
MLX_GLOBAL_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ScaledDotProductAttentionMask", re.compile(r"\bScaledDotProductAttentionMask\b")),
    (
        "mlx_rs::fast::scaled_dot_product_attention",
        re.compile(r"\b(?:mlx_rs::)?fast::scaled_dot_product_attention\b"),
    ),
    (
        "use mlx_rs::fast::{..., scaled_dot_product_attention}",
        re.compile(r"\buse\s+mlx_rs::fast::\{[^;{}]*\bscaled_dot_product_attention\b"),
    ),
)
MLX_LOCAL_CALL_BAN = re.compile(r"(?<![A-Za-z0-9_])scaled_dot_product_attention\s*\(")
MLX_RS_REF = re.compile(r"\bmlx_rs\b")

# Candle raw SDPA / Flash / SOL / Sage / Decode-attention tokens (calls + `use` imports).
CANDLE_GLOBAL_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ops::sdpa(",
        re.compile(r"(?<![A-Za-z0-9_])(?:candle_nn::|nn::)?ops::sdpa\s*\("),
    ),
    (
        "use candle_nn::ops::sdpa",
        re.compile(
            r"\buse\s+(?:candle_nn::|nn::)?ops::(?:sdpa\b|\{[^;]*\bsdpa\b)"
            r"|\buse\s+(?:candle_nn|nn)::\{[^;]*\bops::(?:sdpa\b|\{[^;]*\bsdpa\b)"
        ),
    ),
    (
        "candle_flash_attn::flash_attn",
        re.compile(
            r"\bcandle_flash_attn::flash_attn[A-Za-z0-9_]*\b"
            r"|\buse\s+candle_flash_attn::\{[^;]*\bflash_attn[A-Za-z0-9_]*\b"
        ),
    ),
    (
        "sol_attention::sol_attention",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:candle_quant_kernels::)?sol_attention::sol_attention\b"
            r"|\buse\s+(?:candle_quant_kernels::)?sol_attention::\{[^;]*\bsol_attention\b"
            r"|\buse\s+candle_quant_kernels::\{[^;]*\bsol_attention::"
            r"(?:sol_attention\b|\{[^;]*\bsol_attention\b)"
        ),
    ),
    (
        "sage_attention::sage_attention",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:candle_quant_kernels::)?sage_attention::sage_attention\b"
            r"|\buse\s+(?:candle_quant_kernels::)?sage_attention::\{[^;]*\bsage_attention\b"
            r"|\buse\s+candle_quant_kernels::\{[^;]*\bsage_attention::"
            r"(?:sage_attention\b|\{[^;]*\bsage_attention\b)"
        ),
    ),
    (
        "decode_attention",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:candle_quant_kernels::|decode_attention::)decode_attention(?:_from|_stored|_packed)?\s*\("
            r"|\buse\s+(?:candle_quant_kernels::)?decode_attention::"
            r"(?:decode_attention(?:_from|_stored|_packed)?\b|\{[^;]*\bdecode_attention(?:_from|_stored|_packed)?\b)"
            r"|\buse\s+candle_quant_kernels::decode_attention(?:_from|_stored|_packed)?(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?\s*;"
            r"|\buse\s+candle_quant_kernels::\{[^;]*\bdecode_attention(?:_from|_stored|_packed)?"
            r"(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?\s*[,}]"
            r"|\buse\s+candle_quant_kernels::\{[^;]*\bdecode_attention::"
            r"(?:decode_attention(?:_from|_stored|_packed)?\b|\{[^;]*\bdecode_attention(?:_from|_stored|_packed)?\b)"
        ),
    ),
)

# Names of a private NAG implementation.
NAG_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("normalized_attention_guidance", re.compile(r"\bnormalized_attention_guidance\w*")),
    ("NagOps", re.compile(r"\bNagOps\b")),
    ("guided_target", re.compile(r"\bguided_target\b")),
    ("private NAG layout type", re.compile(r"\b(?:struct|enum|type)\s+Nag\w*Layout\b")),
    ("NAG branch ranges", re.compile(r"\bNag(?:Branch|Output)\b")),
)
# Reads of `phi`: field access, shorthand destructuring, and renamed destructuring. Constructors
# (`NagConfig { phi: 7.0, .. }`) do not match.
NAG_PHI_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (".phi", re.compile(r"\.\s*phi\b")),
    (
        "NagConfig { phi }",
        re.compile(r"\bNagConfig\s*\{(?:[^{}]*,)?\s*(?:ref\s+)?phi\s*[,}]"),
    ),
    (
        "let NagConfig { phi: .. }",
        re.compile(r"\bNagConfig\s*\{[^{}]*\bphi\b[^{}]*\}\s*(?:=(?!=)|:(?!:))"),
    ),
)

# Private PAG detector (rule 5). An attention call is a call whose name has `sdpa` / `attend`,
# or `attn` / `attention` without a planning / bookkeeping word; type paths (`AttnInputs::new`)
# never count.
PAG_SDPA_NAME = re.compile(r"sdpa|attend", re.I)
PAG_ATTN_NAME = re.compile(r"attn|attention", re.I)
PAG_NOT_ATTN_NAME = re.compile(
    r"budget|plan|policy|mask|scale|config|layout|chunk|probe|scope|bias|inputs|record|report"
    r"|kernel",
    re.I,
)
PAG_PATH_CALL = re.compile(
    r"(?<![A-Za-z0-9_.])(?:[A-Za-z_][A-Za-z0-9_]*\s*::\s*)*([A-Za-z_][A-Za-z0-9_]*)"
    r"\s*(?:::\s*<[^<>()]*>\s*)?\("
)
PAG_METHOD_CALL = re.compile(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:::\s*<[^<>()]*>\s*)?\(")
# Value rows: a row slice of `v`, `v_*`, `*_v` or `value(s)`.
PAG_V_NAME = r"(?:v|v_[A-Za-z0-9_]+|[A-Za-z0-9_]+_v|values?)"
PAG_V_ROWS = re.compile(
    rf"(?<![A-Za-z0-9_.]){PAG_V_NAME}\s*\.\s*(?:narrow|slice_axis|split_axis|index|i)\s*\("
    rf"|\b(?:slice_axis|split_sections|split)\s*\(\s*&?\s*{PAG_V_NAME}\s*,"
)
PAG_CONCAT = re.compile(
    r"(?<![A-Za-z0-9_])(?:Tensor\s*::\s*cat|(?:ops\s*::\s*)?concatenate(?:_axis)?)\s*\(\s*&\s*\["
)
PAG_IDENT = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*")
PAG_LOCAL = re.compile(r"(?<![A-Za-z0-9_.:])[a-z_][a-z0-9_]*(?![A-Za-z0-9_]|\s*::|\s*!)")
PAG_LET = re.compile(r"\blet\s+")
PAG_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+")

# Manual SDPA detector ops.
SOFTMAX_OP = re.compile(
    r"(?<![A-Za-z0-9_.])(?:softmax_axis|softmax_last_dim|(?:(?:candle_nn|nn)::)?ops::softmax|softmax)\s*\("
)
FN_KEYWORD_BEFORE = re.compile(r"\bfn\s+$")
MATMUL_OP = re.compile(
    r"(?:\.\s*(?:broadcast_)?matmul(?:_device)?\s*\(|(?<![A-Za-z0-9_.])matmul(?:_device)?\s*\()"
)
CLOSURE_HEAD = re.compile(
    r"(?:^|[\(,={\[\s;:])(?:move\s+)?\|[^|;{}]*[A-Za-z_][^|;{}]*\|(?:\s*->\s*[^{;,)]+)?\s*"
)


def _blank_preserving_newlines(segment: str) -> str:
    return re.sub(r"[^\n]", " ", segment)


def strip_comments_and_strings(text: str) -> str:
    """Blank out comments, string and char literals, preserving byte offsets and newlines."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(_blank_preserving_newlines(text[i:j]))
            i = j
            continue
        raw = RAW_STRING.match(text, i)
        if raw and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            close = '"' + raw.group(1)
            j = text.find(close, i + len(raw.group(0)))
            j = n if j < 0 else j + len(close)
            out.append(_blank_preserving_newlines(text[i:j]))
            i = j
            continue
        if text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j = min(n, j + 1)
            out.append(_blank_preserving_newlines(text[i:j]))
            i = j
            continue
        char = CHAR_LITERAL.match(text, i)
        if char:
            out.append(" " * len(char.group(0)))
            i += len(char.group(0))
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def matching_brace(code: str, open_at: int) -> int:
    depth = 0
    for k in range(open_at, len(code)):
        if code[k] == "{":
            depth += 1
        elif code[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    raise ValueError("unbalanced braces in Rust source")


ITEM_PREFIX = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+|async\s+|unsafe\s+|extern\s+)*"
    r"(mod|fn|impl|struct|enum|trait|use|const|static|type|macro_rules\s*!)\b"
)


def _skip_attributes_and_ws(code: str, pos: int) -> int:
    n = len(code)
    while pos < n:
        while pos < n and code[pos].isspace():
            pos += 1
        if code.startswith("#[", pos):
            depth = 0
            while pos < n:
                if code[pos] == "[":
                    depth += 1
                elif code[pos] == "]":
                    depth -= 1
                    if depth == 0:
                        pos += 1
                        break
                pos += 1
        else:
            break
    return pos


def _cfg_test_item_end(code: str, after_attr: int) -> int:
    """Return exclusive end offset of the item/field/stmt governed by a `#[cfg(test)]` attr."""
    pos = _skip_attributes_and_ws(code, after_attr)
    n = len(code)
    if pos >= n:
        return after_attr

    item = ITEM_PREFIX.match(code, pos)
    if item:
        kw = item.group(1)
        if kw == "use":
            semi = code.find(";", pos)
            return semi + 1 if semi >= 0 else n
        # Scan for the item's terminating `;` or `{...}` body, ignoring nested `()` / `[]`.
        depth = 0
        k = item.end()
        while k < n:
            c = code[k]
            if c in "([":
                depth += 1
            elif c in ")]":
                depth = max(0, depth - 1)
            elif depth == 0:
                if c == ";":
                    return k + 1
                if c == "{":
                    return matching_brace(code, k) + 1
                if c == "}":
                    return k
            k += 1
        return n

    # Field declaration, struct-literal field, or statement inside a block.
    depth = 0
    k = pos
    while k < n:
        c = code[k]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if c in ";,":
                return k + 1
            if c == "{":
                return matching_brace(code, k) + 1
            if c == "}":
                return k
        k += 1
    return n


def cfg_test_spans(code: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans of every `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` item."""
    return [(m.start(), _cfg_test_item_end(code, m.end())) for m in CFG_TEST.finditer(code)]


def rust_production_mask(text: str) -> str:
    """Mask comments, string/char literals, and `#[cfg(test)]` items while keeping line numbers."""
    code = strip_comments_and_strings(text)
    spans = cfg_test_spans(code)
    if not spans:
        return code
    chars = list(code)
    for start, end in spans:
        for idx in range(start, min(end, len(chars))):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def production_functions(mask: str) -> list[tuple[str, int, str]]:
    """Return `(fn_name, body_start_offset, body)` for every production function with a body."""
    found: list[tuple[str, int, str]] = []
    for m in FN_DECL.finditer(mask):
        depth, k = 0, m.end() - 1
        while k < len(mask):
            c = mask[k]
            if c in "(<[":
                depth += 1
            elif c in ")>]":
                depth -= 1
            elif c == "-" and mask.startswith("->", k):
                k += 2
                continue
            elif depth <= 0 and c == ";":
                k = -1
                break
            elif depth <= 0 and c == "{":
                break
            k += 1
        if k < 0 or k >= len(mask):
            continue
        end = matching_brace(mask, k)
        found.append((m.group(1), k, mask[k : end + 1]))
    return found


def _pure_softmax_closure_spans(body: str) -> list[tuple[int, int]]:
    """Spans of `|params| ...` closures that contain no `matmul` (e.g., AttentionOp callbacks)."""
    spans: list[tuple[int, int]] = []
    n = len(body)
    for m in CLOSURE_HEAD.finditer(body):
        pos = m.end()
        if pos >= n:
            continue
        if body[pos] == "{":
            end = matching_brace(body, pos) + 1
        else:
            depth = 0
            k = pos
            while k < n:
                c = body[k]
                if c in "([{":
                    depth += 1
                elif c in ")]}":
                    if depth == 0:
                        break
                    depth -= 1
                elif depth == 0 and c in ",;":
                    break
                k += 1
            end = k
        closure_body = body[pos:end]
        if not MATMUL_OP.search(closure_body):
            spans.append((pos, end))
    return spans


def _is_mlx_file(rel: str, mask: str) -> bool:
    return (
        rel.startswith("crates/media/mlx-gen/")
        or rel.startswith("crates/llm/mlx-llm/")
        or rel.startswith("crates/media/gen-cv/")
        or rel.startswith("crates/layers/mlx-layers/")
        or bool(MLX_RS_REF.search(mask))
    )


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def iter_production_rust_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for sub in SCAN_SUBTREES:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel_parts = path.relative_to(root).parts
            if any(part in IGNORED_DIR_PARTS for part in rel_parts):
                continue
            if path.stem == "tests" or path.stem.endswith("_tests"):
                continue
            files.append(path)
    return files


def _private_nag_violations(rel: str, mask: str) -> list[str]:
    if rel in NAG_OWNERS:
        return []
    bans = NAG_BANS if rel == NAG_RECEIPT else NAG_BANS + NAG_PHI_BANS
    return [
        f"{rel}:{_line_number(mask, m.start())}: [private-nag] forbidden `{label}` - declare a "
        f"`gen_core::nag::NagLayout` and use `AttentionOp`; see `{NAG_CONTRACT}`"
        for label, pattern in bans
        for m in pattern.finditer(mask)
    ]


def _concerns_pag(fn_name: str, body: str) -> bool:
    """An identifier with a `pag` word or a `perturb*` word (not `page`, not `propagate`)."""
    for ident in set(PAG_IDENT.findall(f"{fn_name} {body}")):
        for chunk in ident.split("_"):
            for word in PAG_WORD.findall(chunk):
                word = word.lower()
                if word == "pag" or word.startswith("perturb"):
                    return True
    return False


def _attention_calls(text: str) -> list[int]:
    calls = []
    for pattern in (PAG_PATH_CALL, PAG_METHOD_CALL):
        for m in pattern.finditer(text):
            name = m.group(1)
            if name[0].isupper():
                continue
            if PAG_SDPA_NAME.search(name) or (
                PAG_ATTN_NAME.search(name) and not PAG_NOT_ATTN_NAME.search(name)
            ):
                calls.append(m.start(1))
    return calls


def _closing(code: str, open_at: int, opener: str, closer: str) -> int:
    depth = 0
    for i in range(open_at, len(code)):
        if code[i] == opener:
            depth += 1
        elif code[i] == closer:
            depth -= 1
            if depth == 0:
                return i
    return len(code)


def _statement_end(body: str, pos: int) -> int:
    """The `;` ending the statement at `pos`, or the close of its enclosing block."""
    depth = 0
    while pos < len(body):
        c = body[pos]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                return pos
        elif c == ";" and depth == 0:
            return pos
        pos += 1
    return pos


def _let_bindings(body: str) -> list[tuple[int, int, set[str]]]:
    """`(init_start, init_end, bound_names)` for each `let pattern = init;` in source order."""
    found = []
    for m in PAG_LET.finditer(body):
        pos, depth, eq = m.end(), 0, None
        while pos < len(body):
            c = body[pos]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth < 0:
                    break
            elif c == ";" and depth == 0:
                break
            elif (
                c == "="
                and depth == 0
                and body[pos + 1 : pos + 2] not in ("=", ">")
                and body[pos - 1] not in "=!<>"
            ):
                eq = pos
                break
            pos += 1
        if eq is None:
            continue
        pattern = re.sub(r":[^,()=]*", "", body[m.end() : eq])
        names = {n for n in PAG_LOCAL.findall(pattern) if n not in ("mut", "ref")}
        found.append((eq + 1, _statement_end(body, eq + 1), names))
    return found


def _private_pag_splits(fn_name: str, body: str) -> list[int]:
    """Offsets in `body` of concatenations that assemble PAG rows by hand (rule 5)."""
    if not PAG_CONCAT.search(body):
        return []
    concerns_pag = _concerns_pag(fn_name, body)
    events: list[tuple[int, int, tuple[int, int, set[str]]]] = [
        (start, 0, (start, end, names)) for start, end, names in _let_bindings(body)
    ]
    for m in PAG_CONCAT.finditer(body):
        bracket = m.end() - 1
        events.append((m.start(), 1, (bracket + 1, _closing(body, bracket, "[", "]"), set())))
    events.sort(key=lambda event: event[0])

    origins: dict[str, set[int]] = {}
    value_rows: set[str] = set()
    hits = []
    for pos, kind, (start, end, names) in events:
        text = body[start:end]
        calls = {start + offset for offset in _attention_calls(text)}
        rows = bool(PAG_V_ROWS.search(text))
        attention = set(calls)
        for ident in set(PAG_LOCAL.findall(text)):
            attention |= origins.get(ident, set())
            rows = rows or ident in value_rows
        if kind == 0:
            # An attention call's output is attention rows, never value rows.
            rows = rows and not calls
            for name in names:
                origins[name] = set(attention)
                if rows:
                    value_rows.add(name)
                else:
                    value_rows.discard(name)
        elif (attention and rows) or (concerns_pag and len(attention) >= 2):
            hits.append(pos)
    return hits


def check(root: Path = ROOT) -> list[str]:
    """Scan `root` for raw SDPA, manual SDPA, private NAG and private PAG outside their owners."""
    violations: list[str] = []
    matched_fn_allowlist: set[tuple[str, str]] = set()
    existing_files: set[str] = set()

    for path in iter_production_rust_files(root):
        rel = path.relative_to(root).as_posix()
        existing_files.add(rel)
        text = path.read_text(encoding="utf-8")
        mask = rust_production_mask(text)

        violations.extend(_private_nag_violations(rel, mask))
        if rel in CANONICAL_OWNERS:
            continue

        # 1. Hard ban: MLX raw SDPA outside crates/layers/mlx-layers/src/attention.rs.
        for label, pattern in MLX_GLOBAL_BANS:
            for m in pattern.finditer(mask):
                line = _line_number(mask, m.start())
                violations.append(
                    f"{rel}:{line}: [mlx-raw-sdpa] forbidden `{label}` outside `{MLX_OWNER}` - "
                    "route MLX attention through `AttentionOp`"
                )
        if _is_mlx_file(rel, mask):
            for m in MLX_LOCAL_CALL_BAN.finditer(mask):
                line = _line_number(mask, m.start())
                violations.append(
                    f"{rel}:{line}: [mlx-raw-sdpa] forbidden `scaled_dot_product_attention(` "
                    f"outside `{MLX_OWNER}` - route MLX attention through `AttentionOp`"
                )

        # 2. Hard ban: Candle raw SDPA / Flash / SOL / Sage / Decode-attention outside
        #    crates/layers/candle-layers/src/attention.rs.
        for label, pattern in CANDLE_GLOBAL_BANS:
            for m in pattern.finditer(mask):
                line = _line_number(mask, m.start())
                violations.append(
                    f"{rel}:{line}: [candle-raw-sdpa] forbidden `{label}` outside "
                    f"`{CANDLE_OWNER}` - route Candle attention through `AttentionOp`"
                )

        # 5. Private PAG: an attention output concatenated with value rows (or, in a PAG function,
        #    with another attention output) outside the `AttentionOp` files.
        for fn_name, body_start, body in production_functions(mask):
            for offset in _private_pag_splits(fn_name, body):
                violations.append(
                    f"{rel}:{_line_number(mask, body_start + offset)}: [private-pag] `{fn_name}` "
                    "assembles PAG rows by hand - declare them with `AttnPerturbation::PagPrefix` / "
                    "`PagSpan` and use `AttentionOp` (`attend_with_kernel` for a family kernel)"
                )

        # 3. Manual SDPA detector: `matmul ... softmax ... matmul` in one production function.
        if rel in MANUAL_SDPA_FILE_ALLOWLIST or not SOFTMAX_OP.search(mask):
            continue
        for fn_name, body_start, body in production_functions(mask):
            if not SOFTMAX_OP.search(body):
                continue
            matmuls = [m.start() for m in MATMUL_OP.finditer(body)]
            if len(matmuls) < 2:
                continue
            first_mm, last_mm = matmuls[0], matmuls[-1]
            pure_closures = _pure_softmax_closure_spans(body)
            manual_hits = [
                m
                for m in SOFTMAX_OP.finditer(body)
                if first_mm < m.start() < last_mm
                and not FN_KEYWORD_BEFORE.search(body[: m.start()])
                and not any(a <= m.start() < b for a, b in pure_closures)
            ]
            if not manual_hits:
                continue
            key = (rel, fn_name)
            if key in MANUAL_SDPA_FN_ALLOWLIST:
                matched_fn_allowlist.add(key)
                continue
            line = _line_number(mask, body_start + manual_hits[0].start())
            violations.append(
                f"{rel}:{line}: [manual-sdpa] `{fn_name}` open-codes QK^T -> softmax -> @ V "
                "attention - route it through `AttentionOp` (`mlx-layers` / `candle-layers`)"
            )

    # Staleness check for function-level manual-SDPA exceptions whose file exists in `root`.
    for (rel, fn_name), reason in sorted(MANUAL_SDPA_FN_ALLOWLIST.items()):
        if rel in existing_files and (rel, fn_name) not in matched_fn_allowlist:
            violations.append(
                f"{rel}::{fn_name}: [stale-allowlist] manual-SDPA allowlist entry ({reason}) no "
                "longer matches - delete it from `MANUAL_SDPA_FN_ALLOWLIST`"
            )

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root to scan (defaults to this checkout)",
    )
    args = parser.parse_args()
    violations = check(args.root)
    for violation in violations:
        print(violation, file=sys.stderr)
    if not violations:
        print(
            "AttentionOp guard OK "
            f"(owners: {MLX_OWNER}, {CANDLE_OWNER}; "
            f"{len(MANUAL_SDPA_FILE_ALLOWLIST)} file + "
            f"{len(MANUAL_SDPA_FN_ALLOWLIST)} fn documented exceptions)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
