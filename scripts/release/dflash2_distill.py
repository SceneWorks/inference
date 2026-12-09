#!/usr/bin/env python3
"""Domain-adapted DFlash2 LoRA distillation, verification, and export pipeline (SW-7361).

Builds a 100% Apache-2.0 domain-adapted DFlash2 block-draft checkpoint for SceneWorks's
``describer_json`` and abliterated ``h3_expand`` workloads without modifying target model weights
(E1) and with zero MiniMax-H3-Image-PE contamination (E3).

Architecture & Strict Contract
------------------------------
Matches ``core_llm::block_draft::BlockDraftConfig``, ``candle-llm/src/models/block_draft.rs``, and
``mlx-llm/src/models/dflash2.rs`` identically:
- Stored tensors (strictly 81 BF16 tensors for L=5; zero extra or LoRA tensors):
  ``fc.weight``, ``hidden_norm.weight``, ``norm.weight``, per-layer Qwen3 attention/MLP weights +
  two-tap ``attention_conv`` / ``mlp_conv`` (``base_kernel``, ``kernel_projection.weight``), and
  ``candidate_selector.{hidden_projection.weight,predecessor_codebook,successor_codebook}``.
- Supports BOTH:
  - ``--init-from-draft``: LoRA fine-tuning of an Apache-2.0 base DFlash2 draft (default:
    ``SceneWorks/qwen3.8-27b-dflash2`` @ ``9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9`` for
    ``qwen35``, or ``RadixArk/Qwen4-35B-A3B-Dflash2`` @
    ``162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`` for ``qwen4``) against an Apache-2.0 teacher
    (``huihui-ai/Huihui-Qwen3.8-27B-abliterated`` or ``aimeri/Qwen4-35B-A3B-heretic`` /
    ``SceneWorks/qwen4-35b-a3b-heretic-candle/bf16``), merging LoRA weights back into BF16 base
    matrices with zero extra keys.
  - ``--from-scratch``: full-parameter DFlash2 training from random initialization (e.g. causal
    Qwen4 DFlash2 with ``is_causal=True``, ``target_layer_ids=[19, 23, 27, 31, 35]``,
    ``mask_token_id=248077`` against Apache-2.0 ``aimeri/Qwen4-35B-A3B-heretic``).

License Compliance Guard (E3)
-----------------------------
- Refuses any MiniMax-H3-Image-PE weights, outputs, or licensed ``prompt/`` files.
- Refuses any non-Apache-2.0 teacher or base draft (including the old unlicensed revision
  ``cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`` of ``RadixArk/Qwen4-35B-A3B-Dflash2``, any
  RadixArk snapshot lacking an Apache-2.0 ``LICENSE`` file, and any checkpoint directory
  containing ``NO-LICENSE-DECLARED.txt``).
- Every exported checkpoint carries an Apache-2.0 ``LICENSE``, clean ``README.md``, verified
  ``config.json``, and strict BF16 ``model.safetensors``.

Workflow JSON Request (`DFLASH2_DISTILL_REQUEST`)
-------------------------------------------------
All fields are optional; ``{}`` runs ``mode="preflight"`` safely without mutating the Hub::

    {
      "mode": "preflight" | "distill" | "bench-only",
      "target_family": "qwen35" | "qwen4",
      "teacher": "qwen38-abliterated" | "hub:<org>/<name>@<40-hex>" | "<abs path>",
      "teacher_license": "Apache-2.0",
      "init_from_draft": "qwen38-dflash2" | "hub:<org>/<name>@<40-hex>" | "<abs path>" | null,
      "draft_license": "Apache-2.0",
      "from_scratch": false,
      "distilled_draft": "<abs path or hub:... for bench-only>",
      "domains": ["describer_json", "h3_expand"],
      "max_prompts_per_domain": 64,
      "max_new_tokens_extract": 320,
      "extract_batch_size": 8,
      "teacher_top_k": 64,
      "window_stride": 3,
      "max_windows_per_sample": 64,
      "lora_rank": 16,
      "lora_alpha": 32.0,
      "lora_dropout": 0.05,
      "epochs": 3,
      "batch_size": 4,
      "grad_accum": 4,
      "learning_rate": 6e-5,
      "weight_decay": 0.05,
      "kl_weight": 0.85,
      "kl_temperature": 1.0,
      "pos_decay": 0.85,
      "selector_loss_weight": 0.25,
      "seed": 42,
      "publish": false,
      "publish_repo": "SceneWorks/qwen3.8-27b-dflash2-domain",
      "min_publish_acc_delta": 0.25,
      "run_bench": true,
      "bench_precisions": ["q8", "q4"],
      "bench_prompt_sets": ["describer_json", "h3_expand"],
      "bench_max_new_tokens": 256,
      "bench_repeats": 3,
      "wait_minutes": 60
    }
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

# ---------------------------------------------------------------------------
# Pinned Apache-2.0 defaults & compliance constants
# ---------------------------------------------------------------------------

BLOCK_DRAFT_GROUP_SIZE = 64
CANDLE_Q8_BLOCK_SIZE = 32
CANDLE_Q4_K_BLOCK_SIZE = 256
GIB = 1024**3
BENCH_MIN_FREE_VRAM_MIB = 64 * 1024

DEFAULT_QWEN38_TEACHER_REPO = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
DEFAULT_QWEN38_TEACHER_REV = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"
DEFAULT_QWEN38_DRAFT_REPO = "SceneWorks/qwen3.8-27b-dflash2"
DEFAULT_QWEN38_DRAFT_REV = "9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9"

# Qwen4 Apache-2.0 teacher & base DFlash2 draft (RadixArk added Apache-2.0 LICENSE at 162f0a55c).
DEFAULT_QWEN4_TEACHER_REPO = "aimeri/Qwen4-35B-A3B-heretic"
DEFAULT_QWEN4_TEACHER_REV = "589cbbc5b9ca330aaed92a76742048c4614c4059"
DEFAULT_QWEN4_BF16_REPO = "SceneWorks/qwen4-35b-a3b-heretic-candle"
DEFAULT_QWEN4_BF16_REV = "9a1d3dffbce02341d25fde2cd36f4ce930945864"
DEFAULT_QWEN4_DRAFT_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DEFAULT_QWEN4_DRAFT_REV = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
UNLICENSED_QWEN4_DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"

NAMED_PINS: dict[str, tuple[str, str, str, str]] = {
    "qwen38-abliterated": (
        DEFAULT_QWEN38_TEACHER_REPO,
        DEFAULT_QWEN38_TEACHER_REV,
        "",
        "Apache-2.0",
    ),
    "qwen38-dflash2": (
        DEFAULT_QWEN38_DRAFT_REPO,
        DEFAULT_QWEN38_DRAFT_REV,
        "",
        "Apache-2.0",
    ),
    "qwen4-heretic": (
        DEFAULT_QWEN4_TEACHER_REPO,
        DEFAULT_QWEN4_TEACHER_REV,
        "",
        "Apache-2.0",
    ),
    "qwen4-heretic-bf16": (
        DEFAULT_QWEN4_BF16_REPO,
        DEFAULT_QWEN4_BF16_REV,
        "bf16",
        "Apache-2.0",
    ),
    "qwen4-dflash2": (
        DEFAULT_QWEN4_DRAFT_REPO,
        DEFAULT_QWEN4_DRAFT_REV,
        "",
        "Apache-2.0",
    ),
}

HUB_PIN_RE = re.compile(
    r"^hub:(?P<repo>[A-Za-z0-9._-]+/[A-Za-z0-9._-]+)@(?P<rev>[0-9a-f]{40})(?:/(?P<subpath>.+))?$"
)
PUBLISH_REPO_RE = re.compile(r"^SceneWorks/[A-Za-z0-9._-]+$")
URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://|^[A-Za-z][A-Za-z0-9+.-]+:")
WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")

ALLOWED_APACHE_LICENSES = frozenset({"apache-2.0", "apache 2.0", "apache-2"})

# Substrings that MUST NEVER appear in any teacher, base draft, prompt source, or input path.
FORBIDDEN_SOURCE_PATTERNS = (
    "minimax-h3-image-pe",
    "minimax_h3_image_pe",
    "minimax-h3-image",
    "minimax_h3_image",
    "minimax-h3-community",
    UNLICENSED_QWEN4_DRAFT_REV,
    "no-license-declared",
)

FORBIDDEN_PROMPT_FILE_SUBPATHS = (
    "prompt/t2i/system_prompt.txt",
    "prompt/t2i/task_prompt.txt",
    "prompt/edit/task_prompt.txt",
    "prompt/manifest.json",
)

FORBIDDEN_LICENSE_TEXT_MARKERS = (
    "minimax-h3-image community license",
    "minimax community license",
    "no license declared",
    "non-commercial",
)

DEFAULT_LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    "fc",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "kernel_projection",
    "hidden_projection",
)

# Canonical Qwen3.8-27B and Qwen4-35B-A3B DFlash2 configs matching core-llm/src/block_draft/tests.rs
QWEN38_27B_DFLASH2_CONFIG: dict[str, Any] = {
    "architectures": ["DFlash2DraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "is_causal": False,
    "dflash_config": {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 248070,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 19, 33, 47, 61],
    },
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17408,
    "layer_types": ["sliding_attention"] * 5,
    "max_position_embeddings": 262144,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 64,
    "pad_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "transformers_version": "5.15.0",
    "use_cache": True,
    "use_sliding_window": True,
    "vocab_size": 248320,
}

QWEN4_35B_DFLASH2_CONFIG: dict[str, Any] = {
    "architectures": ["DFlash2DraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_sink_bias": False,
    "bos_token_id": None,
    "is_causal": True,
    "dflash_config": {
        "attention_mode": "gqa",
        "attention_sink_bias": False,
        "attention_value_scale": None,
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "final_logit_softcapping": None,
        "mask_token_id": 248077,
        "num_target_layers": None,
        "output_multiplier": 1.0,
        "projector_type": None,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [19, 23, 27, 31, 35],
    },
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "layer_types": ["sliding_attention"] * 5,
    "max_position_embeddings": 262144,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 5,
    "num_key_value_heads": 2,
    "num_target_layers": None,
    "pad_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "partial_rotary_factor": 1.0,
        "rope_theta": 10000000,
        "rope_type": "default",
        "use_fope": False,
    },
    "rope_scaling": {
        "partial_rotary_factor": 1.0,
        "rope_theta": 10000000,
        "rope_type": "default",
        "use_fope": False,
    },
    "rope_theta": 10000000,
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_gemma_norm": False,
    "use_sliding_window": True,
    "vocab_size": 248320,
}

TARGET_SPECS: dict[str, dict[str, int | str]] = {
    "qwen35": {
        "family": "qwen35",
        "hidden_size": 5120,
        "num_layers": 64,
        "vocab_size": 248320,
        "tokenizer_vocab": 248077,
    },
    "qwen4": {
        "family": "qwen4",
        "hidden_size": 2048,
        "num_layers": 40,
        "vocab_size": 248320,
        "tokenizer_vocab": 248077,
    },
}


class DistillError(RuntimeError):
    """Base error for distillation contract, request, or validation failures."""


class LicenseComplianceError(DistillError):
    """Raised when any input source violates Apache-2.0 / MiniMax exclusion rules."""


class ContractValidationError(DistillError):
    """Raised when a DFlash2 config or exported checkpoint violates BlockDraftConfig."""


class PromptDisjointnessError(DistillError):
    """Raised when training prompts overlap the evaluation set or MiniMax prompts."""


# ---------------------------------------------------------------------------
# License & MiniMax Exclusion Guard
# ---------------------------------------------------------------------------


def _normalize_license(raw: str | None) -> str:
    return (raw or "").strip().lower()


def validate_source_license(
    source: str | Path,
    declared_license: str | None,
    *,
    role: str,
) -> None:
    """Enforce strict Apache-2.0 provenance and zero MiniMax / undeclared-license contamination."""
    text = str(source).replace("\\", "/")
    lower = text.lower()
    for forbidden in FORBIDDEN_SOURCE_PATTERNS:
        if forbidden in lower:
            raise LicenseComplianceError(
                f"{role} source {source!r} is forbidden by license policy (matched {forbidden!r}): "
                "MiniMax-H3-Image-PE (§V.3/§V.4) and unlicensed revisions (including "
                f"RadixArk/Qwen4-35B-A3B-Dflash2@{UNLICENSED_QWEN4_DRAFT_REV} / "
                "NO-LICENSE-DECLARED.txt) may never be used for distillation."
            )
    for forbidden_file in FORBIDDEN_PROMPT_FILE_SUBPATHS:
        if forbidden_file in lower:
            raise LicenseComplianceError(
                f"{role} path {source!r} references forbidden licensed prompt file {forbidden_file!r}"
            )
    norm_lic = _normalize_license(declared_license)
    if norm_lic not in ALLOWED_APACHE_LICENSES:
        raise LicenseComplianceError(
            f"{role} {source!r} declares license {declared_license!r}; "
            "only Apache-2.0 sources are permitted for DFlash2 distillation."
        )

    path = Path(source)
    if path.exists() and path.is_dir():
        if (path / "NO-LICENSE-DECLARED.txt").exists():
            raise LicenseComplianceError(
                f"{role} directory {path} contains NO-LICENSE-DECLARED.txt and cannot be fine-tuned"
            )
        if (path / "prompt").is_dir():
            for rel in FORBIDDEN_PROMPT_FILE_SUBPATHS:
                if (path / rel).exists():
                    raise LicenseComplianceError(
                        f"{role} directory {path} contains licensed MiniMax prompt file {rel}"
                    )
        license_files = [
            p for p in (path / "LICENSE", path / "LICENSE.txt", path / "LICENSE.md") if p.is_file()
        ]
        if "radixark" in lower and not license_files:
            raise LicenseComplianceError(
                f"{role} directory {path} is missing an Apache-2.0 LICENSE file; "
                f"pin an Apache-2.0 revision such as {DEFAULT_QWEN4_DRAFT_REV}"
            )
        for lic_path in license_files:
            content = lic_path.read_text(encoding="utf-8", errors="replace").lower()
            for marker in FORBIDDEN_LICENSE_TEXT_MARKERS:
                if marker in content:
                    raise LicenseComplianceError(
                        f"{role} LICENSE {lic_path} contains forbidden license marker {marker!r}"
                    )
            if "apache license" not in content and "apache-2.0" not in content:
                raise LicenseComplianceError(
                    f"{role} LICENSE {lic_path} does not declare Apache License 2.0"
                )
        readme = path / "README.md"
        if readme.is_file():
            head = readme.read_text(encoding="utf-8", errors="replace")[:4096].lower()
            for marker in FORBIDDEN_LICENSE_TEXT_MARKERS:
                if marker in head:
                    raise LicenseComplianceError(
                        f"{role} README {readme} contains forbidden license marker {marker!r}"
                    )


def apache2_license_text() -> str:
    """Return canonical Apache-2.0 LICENSE text from the repository root."""
    root_license = REPOSITORY / "LICENSE"
    if root_license.is_file():
        text = root_license.read_text(encoding="utf-8")
        if "Apache License" in text and "Version 2.0" in text:
            return text
    return (
        "                                 Apache License\n"
        "                           Version 2.0, January 2004\n"
        "                        http://www.apache.org/licenses/\n\n"
        "Licensed under the Apache License, Version 2.0 (the \"License\");\n"
        "you may not use this file except in compliance with the License.\n"
        "You may obtain a copy of the License at\n\n"
        "    http://www.apache.org/licenses/LICENSE-2.0\n\n"
        "Unless required by applicable law or agreed to in writing, software\n"
        "distributed under the License is distributed on an \"AS IS\" BASIS,\n"
        "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "See the License for the specific language governing permissions and\n"
        "limitations under the License.\n"
    )


# ---------------------------------------------------------------------------
# Strict BlockDraftConfig Contract & Safetensors Inspector (Pure Python)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedDFlash2Config:
    """Backend-neutral DFlash2 geometry parsed identically to ``core_llm::BlockDraftConfig``."""

    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    num_target_layers: int | None
    sliding_window: int | None
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    causal: bool
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None

    @property
    def tap_width(self) -> int:
        return len(self.target_layer_ids) * self.hidden_size

    @property
    def conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def max_depth(self) -> int:
        return max(0, self.block_size - 1)

    @property
    def context_rows(self) -> int | None:
        if self.sliding_window is None:
            return None
        return max(1, self.sliding_window - 1)


def _absent(mapping: Mapping[str, Any], key: str) -> bool:
    val = mapping.get(key)
    return val is None or val is False


def _req_uint(mapping: Mapping[str, Any], key: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ContractValidationError(f"`{key}` is missing or not a non-negative integer")
    return val


def _req_float(mapping: Mapping[str, Any], key: str) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractValidationError(f"`{key}` is missing or not a number")
    return float(val)


def parse_dflash2_config(raw: Mapping[str, Any]) -> ParsedDFlash2Config:
    """Parse a DFlash2 ``config.json`` under the exact rules of ``core_llm::BlockDraftConfig``."""
    archs = raw.get("architectures")
    if not isinstance(archs, list) or "DFlash2DraftModel" not in archs:
        raise ContractValidationError("`architectures` must contain `DFlash2DraftModel`")

    is_speculators = raw.get("speculators_model_type") == "dflash2"
    if is_speculators:
        t_raw = raw.get("transformer_layer_config")
        if not isinstance(t_raw, Mapping):
            raise ContractValidationError("missing `transformer_layer_config`")
        d = raw
    else:
        t_raw = raw
        d = raw.get("dflash_config")
        if not isinstance(d, Mapping):
            raise ContractValidationError("missing `dflash_config`")

    for forbidden_head in (
        "selected_prefix_code_bridge",
        "selected_prefix_feature_writes",
        "selected_prefix_last_write_refine",
        "projector_type",
        "attention_sink_bias",
        "attention_value_scale",
    ):
        if not _absent(d, forbidden_head):
            raise ContractValidationError(
                f"`{forbidden_head}` is a head a DFlash2 draft does not have"
            )
    if raw.get("code_bridge_second_pass") is not None:
        raise ContractValidationError(
            "`code_bridge_second_pass` is a head a DFlash2 draft does not have"
        )
    for key in ("attention_sink_bias", "use_gemma_norm"):
        if not (_absent(raw, key) and _absent(t_raw, key)):
            raise ContractValidationError(f"`{key}` is not supported")
    if not _absent(d, "sample_from_anchor"):
        raise ContractValidationError("`sample_from_anchor` = true is not supported")
    if d.get("attention_mode") not in (None, "gqa"):
        raise ContractValidationError('DFlash2 requires `attention_mode` = "gqa"')

    for key, want in (
        ("model_type", "qwen3"),
        ("hidden_act", "silu"),
        ("attention_bias", False),
    ):
        if key in t_raw and t_raw[key] is not None and t_raw[key] != want:
            raise ContractValidationError(f"DFlash2 requires `{key}` = {want!r}")

    for rope_key in ("rope_parameters", "rope_scaling"):
        rope = t_raw.get(rope_key)
        if rope is None:
            continue
        if not isinstance(rope, Mapping):
            raise ContractValidationError(f"`{rope_key}` must be an object")
        if rope.get("rope_type") not in (None, "default") or rope.get("type") not in (
            None,
            "default",
        ):
            raise ContractValidationError(f"only default RoPE is supported (got `{rope_key}`)")
        if rope.get("partial_rotary_factor") not in (None, 1, 1.0):
            raise ContractValidationError(f"only full rotary is supported (got `{rope_key}`)")
        if not _absent(rope, "use_fope"):
            raise ContractValidationError(f"FoPE is not supported (got `{rope_key}`)")

    rope_theta = t_raw.get("rope_theta")
    if rope_theta is None and isinstance(t_raw.get("rope_parameters"), Mapping):
        rope_theta = t_raw["rope_parameters"].get("rope_theta")
    if isinstance(rope_theta, bool) or not isinstance(rope_theta, (int, float)):
        raise ContractValidationError("missing `rope_theta`")

    hidden_size = _req_uint(t_raw, "hidden_size")
    if raw.get("target_hidden_size") is not None:
        th = _req_uint(raw, "target_hidden_size")
        if th != hidden_size:
            raise ContractValidationError(
                f"target_hidden_size {th} != hidden_size {hidden_size}"
            )
    num_hidden_layers = _req_uint(t_raw, "num_hidden_layers")
    intermediate_size = _req_uint(t_raw, "intermediate_size")
    num_attention_heads = _req_uint(t_raw, "num_attention_heads")
    num_key_value_heads = _req_uint(t_raw, "num_key_value_heads")
    head_dim = _req_uint(t_raw, "head_dim")
    vocab_size = _req_uint(t_raw, "vocab_size")
    rms_norm_eps = _req_float(t_raw, "rms_norm_eps")

    for container in (t_raw, d):
        if container.get("draft_vocab_size") is not None:
            dv = _req_uint(container, "draft_vocab_size")
            if dv != vocab_size:
                raise ContractValidationError(f"draft_vocab_size {dv} != vocab_size {vocab_size}")

    conv_kernel_size = _req_uint(d, "conv_kernel_size")
    conv_group_size = _req_uint(d, "conv_group_size")
    if conv_kernel_size <= 0:
        raise ContractValidationError("`conv_kernel_size` must be > 0")
    if conv_group_size <= 0 or hidden_size % conv_group_size != 0:
        raise ContractValidationError(
            f"hidden_size {hidden_size} is not divisible by conv_group_size {conv_group_size}"
        )

    selector_rank = _req_uint(d, "selector_rank")
    selector_top_k = _req_uint(d, "selector_top_k")
    if selector_rank <= 0 or selector_top_k <= 0:
        raise ContractValidationError("`selector_rank` and `selector_top_k` must be > 0")
    if selector_top_k > vocab_size:
        raise ContractValidationError(
            f"selector_top_k {selector_top_k} exceeds vocab_size {vocab_size}"
        )

    if num_attention_heads == 0 or num_key_value_heads == 0 or head_dim == 0:
        raise ContractValidationError("invalid attention head counts or head_dim")
    if num_attention_heads % num_key_value_heads != 0:
        raise ContractValidationError("num_attention_heads must be divisible by num_key_value_heads")
    if head_dim % 2 != 0:
        raise ContractValidationError("head_dim must be even for RoPE")
    if num_hidden_layers == 0 or intermediate_size == 0:
        raise ContractValidationError("num_hidden_layers and intermediate_size must be > 0")

    layer_types = t_raw.get("layer_types")
    uses_sw = bool(t_raw.get("use_sliding_window", False))
    declares_sw = uses_sw or (
        isinstance(layer_types, list) and "sliding_attention" in layer_types
    )
    if declares_sw:
        sw = t_raw.get("sliding_window")
        max_wl = t_raw.get("max_window_layers", num_hidden_layers)
        wl_ok = (
            (max_wl >= num_hidden_layers) if is_speculators else (max_wl == num_hidden_layers)
        )
        if (
            not uses_sw
            or layer_types != ["sliding_attention"] * num_hidden_layers
            or not wl_ok
            or not isinstance(sw, int)
            or isinstance(sw, bool)
            or sw <= 0
        ):
            raise ContractValidationError(
                "only one sliding window on every draft layer is supported"
            )
        sliding_window: int | None = sw
    else:
        if layer_types is not None and layer_types != ["full_attention"] * num_hidden_layers:
            raise ContractValidationError("unsupported `layer_types`")
        sliding_window = None

    sliding = isinstance(layer_types, list) and "sliding_attention" in layer_types
    if "sliding_window_non_causal" in d and d["sliding_window_non_causal"] is not None:
        if not isinstance(d["sliding_window_non_causal"], bool):
            raise ContractValidationError("`sliding_window_non_causal` must be boolean")
        causal = not d["sliding_window_non_causal"]
    else:
        raw_causal = raw.get("is_causal")
        if raw_causal is None:
            raw_causal = t_raw.get("is_causal")
        if raw_causal is None:
            causal = sliding
        elif isinstance(raw_causal, bool):
            causal = raw_causal
        else:
            raise ContractValidationError("`is_causal` must be boolean")

    if "block_size" in d and d["block_size"] is not None:
        block_size = _req_uint(d, "block_size")
    elif "block_size" in t_raw and t_raw["block_size"] is not None:
        block_size = _req_uint(t_raw, "block_size")
    else:
        block_size = 16
    if block_size < 2:
        raise ContractValidationError(f"block_size {block_size} < 2")

    mask_token_id = d.get("mask_token_id")
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise ContractValidationError("missing `mask_token_id`")

    if is_speculators:
        aux = d.get("aux_hidden_state_layer_ids")
        if not isinstance(aux, list) or not aux:
            raise ContractValidationError("missing `aux_hidden_state_layer_ids`")
        ids = []
        for idx in aux:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
                raise ContractValidationError("`aux_hidden_state_layer_ids` must be 1-based ints")
            ids.append(idx - 1)
        target_layer_ids = tuple(ids)
    else:
        tids = d.get("target_layer_ids")
        if not isinstance(tids, list) or not tids:
            raise ContractValidationError("missing `target_layer_ids`")
        for idx in tids:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise ContractValidationError("`target_layer_ids` must contain non-negative ints")
        target_layer_ids = tuple(tids)

    num_target_layers = raw.get("num_target_layers")
    if num_target_layers is None:
        num_target_layers = d.get("num_target_layers")
    if num_target_layers is not None and (
        isinstance(num_target_layers, bool) or not isinstance(num_target_layers, int)
    ):
        raise ContractValidationError("`num_target_layers` must be an integer or null")

    input_embedding_scale = float(d.get("input_embedding_scale") or 1.0)
    output_multiplier = float(d.get("output_multiplier") or 1.0)
    softcap_raw = d.get("final_logit_softcapping")
    if softcap_raw is None:
        softcap_raw = t_raw.get("final_logit_softcapping")
    softcap = float(softcap_raw) if isinstance(softcap_raw, (int, float)) and softcap_raw > 0 else None

    return ParsedDFlash2Config(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=rms_norm_eps,
        rope_theta=float(rope_theta),
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
        num_target_layers=num_target_layers,
        sliding_window=sliding_window,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        causal=causal,
        input_embedding_scale=input_embedding_scale,
        output_multiplier=output_multiplier,
        final_logit_softcapping=softcap,
    )


def expected_dflash2_tensors(cfg: ParsedDFlash2Config) -> list[tuple[str, list[int]]]:
    """Exact stored tensor names and shapes expected by ``core_llm::BlockDraftConfig::tensors``."""
    h = cfg.hidden_size
    q = cfg.num_attention_heads * cfg.head_dim
    kv = cfg.num_key_value_heads * cfg.head_dim
    hd = cfg.head_dim
    inter = cfg.intermediate_size
    v = cfg.vocab_size
    k_conv = cfg.conv_kernel_size
    g_conv = cfg.conv_groups
    r = cfg.selector_rank

    out: list[tuple[str, list[int]]] = [
        ("fc.weight", [h, cfg.tap_width]),
        ("hidden_norm.weight", [h]),
        ("norm.weight", [h]),
    ]
    for layer in range(cfg.num_hidden_layers):
        p = f"layers.{layer}."
        out.extend(
            [
                (f"{p}input_layernorm.weight", [h]),
                (f"{p}post_attention_layernorm.weight", [h]),
                (f"{p}self_attn.q_proj.weight", [q, h]),
                (f"{p}self_attn.k_proj.weight", [kv, h]),
                (f"{p}self_attn.v_proj.weight", [kv, h]),
                (f"{p}self_attn.o_proj.weight", [h, q]),
                (f"{p}self_attn.q_norm.weight", [hd]),
                (f"{p}self_attn.k_norm.weight", [hd]),
                (f"{p}mlp.gate_proj.weight", [inter, h]),
                (f"{p}mlp.up_proj.weight", [inter, h]),
                (f"{p}mlp.down_proj.weight", [h, inter]),
                (f"{p}attention_conv.base_kernel", [2, k_conv, h]),
                (f"{p}attention_conv.kernel_projection.weight", [2 * k_conv * g_conv, h]),
                (f"{p}mlp_conv.base_kernel", [2, k_conv, h]),
                (f"{p}mlp_conv.kernel_projection.weight", [2 * k_conv * g_conv, h]),
            ]
        )
    out.extend(
        [
            ("candidate_selector.hidden_projection.weight", [r, h]),
            ("candidate_selector.predecessor_codebook", [v, r]),
            ("candidate_selector.successor_codebook", [v, r]),
        ]
    )
    return out


def quantized_dflash2_matrices(cfg: ParsedDFlash2Config) -> list[str]:
    """Exact matrices quantized at load by MLX/Candle (``BlockDraftConfig::quantized_matrices``)."""
    out = ["fc.weight"]
    for layer in range(cfg.num_hidden_layers):
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            out.append(f"layers.{layer}.{name}.weight")
        out.append(f"layers.{layer}.attention_conv.kernel_projection.weight")
        out.append(f"layers.{layer}.mlp_conv.kernel_projection.weight")
    out.append("candidate_selector.hidden_projection.weight")
    return out


def dflash2_memory_bytes(cfg: ParsedDFlash2Config) -> dict[str, int]:
    """Exact BF16 payload, Q8/Q4 resident bytes, and load bytes matching ``BlockDraftConfig``."""
    tensors = dict(expected_dflash2_tensors(cfg))
    quantized = set(quantized_dflash2_matrices(cfg))

    def _elems(shape: Sequence[int]) -> int:
        prod = 1
        for d in shape:
            prod *= d
        return max(1, prod)

    bf16_bytes = sum(_elems(shape) * 2 for shape in tensors.values())

    def _resident(bits: int) -> int:
        total = 0
        for name, shape in tensors.items():
            elems = _elems(shape)
            if name in quantized:
                out_dim, in_dim = shape[0], shape[1]
                groups = out_dim * ((in_dim + BLOCK_DRAFT_GROUP_SIZE - 1) // BLOCK_DRAFT_GROUP_SIZE)
                total += elems * bits // 8 + groups * 4
            else:
                total += elems * 2
        return total

    # Load groups: one per layer, plus head (fc, hidden_norm, norm, candidate_selector.*)
    group_windows = []
    for layer in range(cfg.num_hidden_layers):
        prefix = f"layers.{layer}."
        win = sum(
            _elems(shape) * 2
            for name, shape in tensors.items()
            if name.startswith(prefix) and name in quantized
        )
        group_windows.append(win)
    head_win = sum(
        _elems(tensors[name]) * 2
        for name in (
            "fc.weight",
            "candidate_selector.hidden_projection.weight",
        )
        if name in quantized
    )
    group_windows.append(head_win)
    largest_window = max(group_windows)
    q8_resident = _resident(8)
    q4_resident = _resident(4)
    return {
        "bf16_payload_bytes": bf16_bytes,
        "largest_group_window_bytes": largest_window,
        "q8_resident_bytes": q8_resident,
        "q4_resident_bytes": q4_resident,
        "q8_load_bytes": q8_resident + 2 * largest_window,
        "q4_load_bytes": q4_resident + 2 * largest_window,
    }


def check_target_compatibility(
    cfg: ParsedDFlash2Config,
    target_family: str,
    target_spec: Mapping[str, Any] | None = None,
) -> list[str]:
    """Mirror ``BlockDraftConfig::mismatches`` for target family compatibility."""
    spec = dict(target_spec or TARGET_SPECS[target_family])
    family = str(spec["family"])
    mismatches: list[str] = []
    if family == "qwen4" and not cfg.causal:
        mismatches.append(
            "target_family: Qwen4 requires a causal DFlash2 draft (`is_causal: true`)"
        )
    if cfg.hidden_size != int(spec["hidden_size"]):
        mismatches.append(
            f"hidden_size: draft {cfg.hidden_size} != target {spec['hidden_size']}"
        )
    if cfg.vocab_size != int(spec["vocab_size"]):
        mismatches.append(f"vocabulary: draft {cfg.vocab_size} != target {spec['vocab_size']}")
    defined = int(spec["vocab_size"]) if family == "qwen4" else int(spec["tokenizer_vocab"])
    if not (0 <= cfg.mask_token_id < min(defined, int(spec["vocab_size"]), cfg.vocab_size)):
        mismatches.append(
            f"mask_token: mask_token_id {cfg.mask_token_id} outside tokenizer ({spec['tokenizer_vocab']}) "
            f"or embedding ({spec['vocab_size']})"
        )
    num_layers = int(spec["num_layers"])
    tapped_bound = max(0, num_layers - 1) if family == "qwen4" else num_layers
    if (
        (cfg.num_target_layers is not None and cfg.num_target_layers != num_layers)
        or len(set(cfg.target_layer_ids)) != len(cfg.target_layer_ids)
        or any(l >= tapped_bound for l in cfg.target_layer_ids)
    ):
        mismatches.append(
            f"target_layers: target_layer_ids {list(cfg.target_layer_ids)} do not fit "
            f"{num_layers}-layer {family} target"
        )
    return mismatches


def read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Read a ``.safetensors`` file header using pure Python (no torch/safetensors required)."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ContractValidationError(f"{path} is truncated (missing safetensors header length)")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ContractValidationError(f"{path} is truncated (incomplete safetensors header)")
    header = json.loads(header_bytes.decode("utf-8"))
    return {k: v for k, v in header.items() if k != "__metadata__"}


def validate_exported_checkpoint(
    checkpoint_dir: Path,
    *,
    target_family: str = "qwen35",
    target_spec: Mapping[str, Any] | None = None,
    require_license: bool = True,
) -> dict[str, Any]:
    """Strictly validate an exported DFlash2 checkpoint against ``BlockDraftConfig`` and Q8/Q4.

    Checks:
    1. ``config.json`` parses cleanly under ``BlockDraftConfig::dflash2`` rules.
    2. Target compatibility (``mismatches`` is empty).
    3. ``model.safetensors`` contains the EXACT expected tensor set (zero missing, zero extra/LoRA),
       exact shapes, and ``BF16`` dtype on every tensor.
    4. Q8 and Q4 quantization geometry compatibility for BOTH MLX (``in_dim % 64 == 0``) and
       Candle/CUDA (``in_dim % 32 == 0``; ``Q4_K`` alignment check recorded).
    5. Apache-2.0 ``LICENSE`` present with zero MiniMax/undeclared-license contamination.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise ContractValidationError(f"checkpoint directory does not exist: {checkpoint_dir}")

    if require_license:
        lic_path = checkpoint_dir / "LICENSE"
        if not lic_path.is_file():
            raise LicenseComplianceError(f"exported checkpoint is missing Apache-2.0 LICENSE: {lic_path}")
        validate_source_license(checkpoint_dir, "Apache-2.0", role="exported checkpoint")

    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        raise ContractValidationError(f"missing {config_path}")
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = parse_dflash2_config(raw_cfg)

    mismatches = check_target_compatibility(cfg, target_family, target_spec)
    if mismatches:
        raise ContractValidationError(
            f"checkpoint does not match target {target_family}: {'; '.join(mismatches)}"
        )

    shards = sorted(checkpoint_dir.glob("*.safetensors"))
    if not shards:
        raise ContractValidationError(f"no .safetensors shards in {checkpoint_dir}")

    stored: dict[str, dict[str, Any]] = {}
    for shard in shards:
        shard_header = read_safetensors_header(shard)
        for name, meta in shard_header.items():
            if name in stored:
                raise ContractValidationError(f"duplicate tensor `{name}` across shards")
            stored[name] = meta

    expected = expected_dflash2_tensors(cfg)
    expected_map = dict(expected)
    errors: list[str] = []
    for name, want_shape in expected:
        meta = stored.get(name)
        if meta is None:
            errors.append(f"`{name}` is missing")
            continue
        got_shape = meta.get("shape")
        if got_shape != want_shape:
            errors.append(f"`{name}` is {got_shape}, expected {want_shape}")
        got_dtype = meta.get("dtype")
        if got_dtype != "BF16":
            errors.append(f"`{name}` has dtype {got_dtype!r}, expected 'BF16'")

    extra = sorted(set(stored.keys()) - set(expected_map.keys()))
    if extra:
        errors.append(f"unused/extra tensors: {', '.join(extra)}")

    # Verify Q8 and Q4 load-time quantization compatibility on MLX & Candle/CUDA.
    quant_names = quantized_dflash2_matrices(cfg)
    q4k_aligned = True
    for name in quant_names:
        shape = expected_map[name]
        if len(shape) != 2:
            errors.append(f"quantized matrix `{name}` is not 2D: {shape}")
            continue
        in_dim = shape[1]
        if in_dim % BLOCK_DRAFT_GROUP_SIZE != 0:
            errors.append(
                f"quantized matrix `{name}` in_dim {in_dim} is not divisible by MLX group_size "
                f"{BLOCK_DRAFT_GROUP_SIZE} (breaks Q8/Q4 load)"
            )
        if in_dim % CANDLE_Q8_BLOCK_SIZE != 0:
            errors.append(
                f"quantized matrix `{name}` in_dim {in_dim} is not divisible by Candle Q8 block "
                f"{CANDLE_Q8_BLOCK_SIZE}"
            )
        if in_dim % CANDLE_Q4_K_BLOCK_SIZE != 0:
            q4k_aligned = False

    if errors:
        raise ContractValidationError("checkpoint tensor contract failed: " + "; ".join(errors))

    memory = dflash2_memory_bytes(cfg)
    return {
        "valid": True,
        "checkpoint_dir": str(checkpoint_dir),
        "target_family": target_family,
        "tensor_count": len(expected),
        "quantized_matrix_count": len(quant_names),
        "mlx_q8_q4_compatible": True,
        "candle_q8_q4_compatible": True,
        "candle_q4_k_superblock_aligned": q4k_aligned,
        "causal": cfg.causal,
        "block_size": cfg.block_size,
        "target_layer_ids": list(cfg.target_layer_ids),
        **memory,
    }


# ---------------------------------------------------------------------------
# Diverse, Disjoint Training Prompt Corpus (ZERO MiniMax Contamination)
# ---------------------------------------------------------------------------

DESCRIBER_TRAINING_SYSTEM = (
    "You are a meticulous visual scene describer. Observe only visible facts. "
    "Return one JSON object and no other text with these seven keys in order: "
    "description, style, camera, composition, lighting, environment, pose. "
    "Use consistent person labels such as man_1 and woman_1."
)

H3_EXPAND_TRAINING_SYSTEM = (
    "You expand a brief visual idea into a detailed scene caption and pick the best matching "
    "aspect ratio. Return compact JSON with fields expanded_caption and aspect_ratio chosen from "
    "16:9, 4:3, 1:1, 3:4, 9:16, 2:3, 3:2, or 21:9."
)

# Known benchmark/eval phrases from core-llm-testkit/src/speculative.rs (NEVER in training set!)
RESERVED_EVAL_PHRASES: tuple[str, ...] = (
    "wet tram stop bench under cool evening rain reflections",
    "amber umbrella while blurred streetlamps glow behind damp brick arcades",
    "wooden drafting stool beside a tall window, resting one forearm on an oak table",
    "inspects brass calipers beside paper blueprints",
    "a lone cyclist pauses on a high mountain pass above drifting mist at sunrise",
    "a glass conservatory filled with ferns and terracotta pots during golden afternoon sunbeams",
)

DESCRIBER_TRAINING_SCENES: tuple[str, ...] = (
    "a harbor fisherman, man_1, coiling blue nylon rope on the stern deck of a weathered wooden trawler as morning sea fog lifts off calm harbor water",
    "a ceramic artist, woman_1, shaping a stoneware bowl on a spinning kick wheel in a sunlit courtyard studio lined with drying clay vessels",
    "two hikers, man_1 and woman_1, pausing beside a timber footbridge over a rocky alpine creek beneath towering spruce trees in crisp midday sun",
    "a jazz trumpeter, man_1, leaning back on a low stage under a single warm tungsten spotlight while brass cymbals gleam softly behind him",
    "a botanist, woman_1, inspecting pressed fern specimens with a magnifying loupe across a slate laboratory bench cluttered with glass jars",
    "a street baker, man_1, lifting sesame flatbread from a brick hearth using a long cedar paddle while pale flour dust hangs in warm oven glow",
    "a violinist, woman_1, tuning her instrument backstage beside velvet theater curtains under cool overhead fluorescent tubes",
    "an architect, man_1, pinning translucent vellum elevations onto a cork wall in a minimalist concrete office lit by angled late afternoon sun",
    "a young skateboarder, person_1, crouching mid-turn along a sun-bleached concrete bowl with palm silhouettes and clear desert sky beyond",
    "a florist, woman_1, trimming eucalyptus stems at a zinc counter surrounded by buckets of peonies, ranunculus, and twine spools",
    "a watchmaker, man_1, adjusting tiny balance gears beneath an articulated desk lamp with steel tweezers and brass trays neatly aligned",
    "a chef, woman_1, plating seared scallops onto matte black stoneware in a bustling stainless-steel kitchen filled with rising steam",
    "a violinist and cellist, woman_1 and man_1, rehearsing side by side on folding chairs in a sunlit parquet loft with tall arched windows",
    "a commuter, man_1, reading a folded newspaper on an empty subway platform tiled in emerald ceramic under flickering cool tube lights",
    "a tailor, woman_1, chalking a herringbone wool lapel spread across a worn mahogany cutting table with brass shears nearby",
    "a surfer, man_1, waxing a cream fiberglass longboard on damp dark sand while low Atlantic waves break under pewter dawn clouds",
    "an archivist, woman_1, wearing white cotton gloves while turning an illuminated parchment ledger in a quiet wood-paneled reading room",
    "a bicycle mechanic, man_1, truing a spoked aluminum wheel mounted in a blue repair stand beside pegboards of chrome wrenches",
    "a dancer, woman_1, tying satin ribbons around her ankle on a scuffed pine rehearsal floor reflected in wall-to-wall studio mirrors",
    "a blacksmith, man_1, holding glowing orange iron tongs over an anvil as bright sparks arc across a shadowed stone smithy",
    "a pastry cook, woman_1, dusting powdered sugar over rows of flaky croissants arranged on parchment-lined aluminum sheet pans",
    "a mountaineer, man_1, tightening crampon straps on a windswept snow ridge with jagged granite peaks glowing pink at first light",
    "a printmaker, woman_1, rolling black relief ink across a carved linoleum block on a heavy cast-iron etching press",
    "a bookseller, man_1, climbing a rolling oak ladder to shelve clothbound volumes in a narrow floor-to-ceiling antique bookshop",
    "a rower, woman_1, gliding a narrow carbon scull across glassy dawn river water past misty willow banks",
    "a barista, man_1, pouring steamed milk into a stoneware cappuccino cup beside a gleaming chrome espresso machine",
    "a weaver, woman_1, passing a wooden shuttle carrying indigo wool yarn through taut warp threads on a broad floor loom",
    "a mechanic, man_1, leaning over the open engine bay of a vintage silver coupe inside a sunlit corrugated-steel garage",
    "a cellist, woman_1, resting her bow against warm maple strings while seated on a carved stone step inside a vaulted cloister",
    "a glassblower, man_1, rotating a molten amber gather on a steel blowpipe in front of a roaring glory-hole furnace",
    "a beekeeper, woman_1, lifting a honey-heavy wooden brood frame in a wildflower meadow under soft hazy afternoon sunlight",
    "a calligrapher, man_1, grinding an inkstick on a wet slate stone beside bamboo brushes and unrolled mulberry paper",
    "a fencer, woman_1, standing en garde in crisp white canvas jacket with wire mask tucked beneath her left arm in a timber gymnasium",
    "a carpenter, man_1, planing curls of pale cedar off a workbench plank while golden dust drifts through high clerestory windows",
    "a sailor, woman_1, hauling a braided halyard on the heeled teak deck of a sloop slicing through cobalt coastal chop",
    "a potter, man_1, glazing bisque-fired mugs by dipping them into a galvanized bucket of pale celadon slip",
    "a street violinist, woman_1, playing beneath stone colonnades while autumn plane leaves drift across dry granite paving",
    "a chemist, man_1, titrating a pale turquoise solution into an Erlenmeyer flask inside a brightly lit glass fume hood",
    "a painter, woman_1, mixing ultramarine oil pigment with a palette knife in front of an unfinished coastal canvas on a heavy easel",
    "a percussionist, man_1, striking tuned wooden marimba bars with yarn mallets inside a reverberant brick recording room",
    "a gardener, woman_1, pruning climbing rose canes along a weathered limestone wall in cool crisp spring morning light",
    "a luthier, man_1, clamping thin spruce soundboard braces inside an acoustic guitar mold surrounded by chisels and hide glue pots",
    "a photographer, woman_1, advancing medium-format film on a waist-level twin-lens camera along a breezy limestone sea wall",
    "a chef and apprentice, man_1 and woman_1, rolling hand-cut tagliatelle dough across a wide floured beechwood board",
    "a librarian, woman_1, sorting returned hardcovers on a steel book cart beside sunlit oak carrels and brass banker lamps",
    "a stone carver, man_1, tapping a steel point chisel into pale limestone relief foliage inside an airy dusty studio",
    "a runner, woman_1, lacing trail shoes on a mossy basalt boulder beside a quiet conifer forest path at sunrise",
    "a watch collector, man_1, examining an antique brass marine chronometer resting in a velvet-lined mahogany box under soft window light",
    "a violin restorer, woman_1, scraping hide glue residue from a maple bridge blank beside tiny brass finger planes under steady north skylight",
    "a lighthouse technician, man_1, polishing curved Fresnel glass prisms inside a whitewashed lantern gallery overlooking choppy silver swells",
    "two marine biologists, man_1 and woman_1, logging tidepool sea-star measurements on waterproof clipboards along barnacle-crusted basalt ledges at low tide",
    "a shoemaker, man_1, hammering brass tacks into a thick leather outsole braced on a cast-iron cobbler last in a dimly lit neighborhood shop",
    "an astronomer, woman_1, adjusting counterweight collars on a brass refractor telescope beneath an open wooden dome at deep blue twilight",
    "a cooper, man_1, driving galvanized steel hoops down onto toasted white oak barrel staves with a heavy mallet in a sunlit courtyard",
    "a botanical illustrator, woman_1, stippling fine India ink veins onto cream watercolor paper beside freshly cut magnolia blossoms",
    "a chimney sweep, man_1, coiling flexible fiberglass rods on a slate roof terrace while morning mist drifts between terracotta chimney pots",
    "a glass engraver, woman_1, guiding a crystal goblet against a spinning copper wheel illuminated by a focused halogen bench lamp",
    "a horse farrier, man_1, rasping a freshly fitted iron horseshoe beside an open pickup forge under broad pecan tree shade",
    "a map conservator, woman_1, flattening a folded nineteenth-century nautical chart beneath glass weights on a wide birch worktable",
    "a harpist, woman_1, tuning gilded nylon strings in the hushed wings of a timber concert hall before evening doors open",
    "a cheesemaker, man_1, turning clothbound wheels of aged cheddar along cool cedar ripening racks inside a vaulted stone cellar",
    "a kite maker, person_1, gluing split bamboo spars onto translucent crimson silk tissue spread across a bright tatami studio floor",
    "a ferry deckhand, man_1, securing thick hemp mooring lines around a painted iron bollard as harbor gulls wheel in crisp afternoon wind",
    "a stained-glass artisan, woman_1, soldering narrow lead came strips around cobalt and amber cathedral glass panels on a chalk-marked bench",
)

H3_EXPAND_TRAINING_IDEAS: tuple[str, ...] = (
    "A rusted icebreaker ship cutting slowly through fractured sapphire sea ice under a low copper Arctic sun",
    "An underground Tokyo vinyl listening bar at midnight with glowing vacuum tubes and rain streaking the basement window",
    "A wooden suspension bridge swaying above an emerald cloud-forest gorge as silver parrots wheel through rising mist",
    "A macro close-up of frost crystals forming across dark iron railings during a quiet blue-hour freeze",
    "A candlelit medieval scriptorium where dust motes drift past tall lancet windows onto gilded manuscripts",
    "A sleek desert solar observatory shimmering in heat haze beneath towering ochre sandstone mesas at dusk",
    "A slow tracking view through a flooded Venetian courtyard reflecting terracotta facades and hanging lanterns",
    "A red freight locomotive curving across a snow-covered stone viaduct deep inside a pine valley",
    "An antique astronomical clock tower interior filled with interlocking brass gears and shafts of dusty sunlight",
    "A neon-lit rooftop noodle stall in Seoul during a warm summer downpour with steam billowing over wet asphalt",
    "A tranquil moss garden in Kyoto after light drizzle with stepping stones curving around a koi pond",
    "A vintage biplane banking gently over patchwork golden wheat fields and long late-day shadows",
    "An abandoned botanical greenhouse reclaimed by wild ivy, shattered iron panes, and shafts of silver moonlight",
    "A deep-sea hydrothermal vent chimney billowing dark mineral plumes beside translucent bioluminescent shrimp",
    "A bustling Moroccan spice market alley draped in saffron fabric canopies catching sharp shafts of noon sunlight",
    "A lone lighthouse keeper climbing a spiral cast-iron staircase while Atlantic storm spray hammers the lantern glass",
    "A high-speed culinary shot of wild mushrooms tumbling into a cast-iron skillet with rosemary and golden butter",
    "An alpine observatory dome opening its steel shutters toward a crisp Milky Way arc above snowfields",
    "A sunlit Mediterranean limestone village cascading down coastal cliffs toward turquoise coves and bobbing skiffs",
    "A futuristic subterranean maglev station carved from brushed basalt with warm amber directional floor strips",
    "A dense bamboo grove swaying in typhoon wind while green leaves spiral through shafts of diffused silver rain",
    "A handcrafted wooden sailboat hull taking shape inside a cavernous waterfront boatyard smelling of cedar shavings",
    "A twilight carnival Ferris wheel reflected upside down in a rain-filled gravel puddle beside deserted ticket booths",
    "A herd of wild horses galloping across shallow tidal flats spraying sunlit saltwater mist into golden evening air",
    "A minimalist concrete tea pavilion cantilevered above a rocky basalt waterfall in cool overcast mountain air",
    "A close-up of a mechanical typewriter hammering black ink onto textured cotton paper beneath a green banker lamp",
    "A quiet Nordic fjord ferry gliding past sheer granite walls streaked with melting glacial cascades",
    "A bustling night flower market in Bangkok illuminated by bare bulbs over mounds of marigolds and jasmine garlands",
    "A lone astronaut inspecting frost-covered solar arrays on a shadowed lunar crater rim with crescent Earth overhead",
    "A grand art-deco train concourse at dawn with long diagonal sunbeams slicing across terrazzo floors",
    "A weathered cedar tea house perched beside steaming volcanic hot springs during a silent winter snowfall",
    "A documentary shot of an antique letterpress printing bold crimson posters on heavy cream rag stock",
    "A winding coastal highway carved into basalt sea cliffs as low marine fog rolls over Pacific surf",
    "An atmospheric jazz rehearsal inside a converted Brooklyn brick warehouse lined with acoustic baffles and brass horns",
    "A slow aerial reveal of terraced emerald rice paddies shimmering like stacked mirrors under rose-gold sunrise",
    "A close-up of molten bronze pouring from a ceramic crucible into a sand-cast sculpture mold in a dark foundry",
    "A quiet desert caravan silhouetted against wind-rippled coral dunes beneath a deep indigo twilight sky",
    "A snow-dusted timber library with roaring stone hearth, leather armchairs, and frosted mullioned panes",
    "A sunlit Mediterranean olive press room with granite millstones, terracotta amphorae, and golden oil trickling",
    "A dramatic storm front rolling across endless Montana prairie grasslands with distant lightning forks",
    "A traditional wooden puppet theater backstage filled with carved marionettes, painted backdrops, and warm footlights",
    "A slow underwater glide through a towering Pacific kelp forest pierced by shimmering vertical sun shafts",
    "A historic dry-dock shipyard at dusk with welding sparks cascading down a riveted steel hull",
    "A quiet orchard at harvest twilight with wooden ladders leaning against gnarled apple trees and wicker baskets",
    "A sleek steam-bent walnut violin workshop bathed in soft northern skylight with hanging varnished scrolls",
    "A misty highland stone bridge reflected perfectly in dark peat water surrounded by rust-colored heather",
    "A vivid street parade of glowing paper dragon lanterns winding down a narrow historic alley at night",
    "A serene desert canyon slot glowing with reflected vermilion bounce light over wind-carved sandstone curves",
    "A solitary wind-carved juniper tree clinging to a chalk sea cliff above turquoise Atlantic surf at golden dusk",
    "An overhead view of narrow timber log rafts drifting down a jade mountain river framed by autumn larch groves",
    "A rain-washed Prague cobblestone tramway curving past glowing amber cafe windows during hushed winter twilight",
    "A vaulted limestone salt cathedral illuminated by deep sapphire uplights along towering hand-hewn pillars",
    "A vintage espresso roastery interior where copper cooling trays swirl glossy dark beans in clouds of fragrant steam",
    "A high-altitude salt flat after brief rain mirroring towering anvil thunderheads across an endless glass horizon",
    "A narrow Venetian bookbindery with stacks of marbled endpapers, brass type drawers, and warm afternoon canal bounce light",
    "A solitary wooden fishing pier extending into glassy bioluminescent bay water under a moonless star-packed sky",
    "A close-up of rain droplets beading on bright crimson Japanese maple leaves overhanging a dark cedar eaves trough",
    "A cavernous nineteenth-century iron market hall bathed in diagonal shafts of morning sun through frosted clerestory glass",
    "A slow tracking shot along a foggy Scottish heather moor where a dry-stone wall vanishes into drifting silver cloud",
    "A warm sunlit courtyard pottery kiln being unbricked at dawn to reveal rows of glowing glazed terracotta amphorae",
    "An aerial view of geometric crimson and ochre salt evaporation ponds beside a quiet turquoise coastal lagoon",
    "A cozy mountain refuge dining room glowing with oil lanterns while heavy snow piles against thick larch window frames",
    "A dramatic low-angle shot of giant sequoia trunks rising into swirling coastal mist with fern-carpeted forest floor below",
    "A sleek silver hydrofoil ferry skimming across choppy cobalt Mediterranean swells leaving twin white foam plumes at sunset",
)


def build_training_prompts(
    domains: Sequence[str] = ("describer_json", "h3_expand"),
    max_prompts_per_domain: int = 64,
) -> list[dict[str, Any]]:
    """Build deterministic, Apache-2.0-clean training prompt records for teacher extraction."""
    prompts: list[dict[str, Any]] = []
    valid_domains = {"describer_json", "h3_expand"}
    for domain in domains:
        if domain not in valid_domains:
            raise DistillError(f"unsupported training domain {domain!r}; expected {sorted(valid_domains)}")

    if "describer_json" in domains:
        for idx, scene in enumerate(DESCRIBER_TRAINING_SCENES[:max_prompts_per_domain]):
            # Alternate greedy (mode) on even indices and production T=0.4 / top_p=0.9 on odd indices.
            sampled = bool(idx % 2 == 1)
            prompts.append(
                {
                    "id": f"train_describer_{idx:03d}",
                    "domain": "describer_json",
                    "enable_thinking": False,
                    "do_sample": sampled,
                    "temperature": 0.4 if sampled else 0.0,
                    "top_p": 0.9 if sampled else 1.0,
                    "messages": [
                        {"role": "system", "content": DESCRIBER_TRAINING_SYSTEM},
                        {
                            "role": "user",
                            "content": f"Produce the JSON scene description for a photograph depicting {scene}.",
                        },
                    ],
                }
            )

    if "h3_expand" in domains:
        for idx, idea in enumerate(H3_EXPAND_TRAINING_IDEAS[:max_prompts_per_domain]):
            prompts.append(
                {
                    "id": f"train_h3_expand_{idx:03d}",
                    "domain": "h3_expand",
                    # Production h3_expand_prompt_set() runs thinking=on on 100% of prompts.
                    "enable_thinking": True,
                    "do_sample": True,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 20,
                    "messages": [
                        {"role": "system", "content": H3_EXPAND_TRAINING_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                "Expand into a vivid cinematic visual prompt and choose its framing "
                                f"aspect ratio: {idea}."
                            ),
                        },
                    ],
                }
            )
    return prompts


def _strip_markdown_fences(text: str) -> str:
    """Strip wrapping markdown code fences (e.g. ````` ```json ... ``` `````) if present."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)```", stripped, flags=re.DOTALL)
    if fence_match is not None:
        return fence_match.group(1).strip()
    stripped = re.sub(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n?", "", stripped)
    stripped = re.sub(r"\n?```\s*$", "", stripped)
    return stripped.strip()


def _extract_first_json_object(text: str) -> tuple[dict[str, Any], str] | None:
    """Locate and decode the first valid top-level JSON object ``{...}`` in ``text``."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                return obj, text[pos:end].strip()
        except json.JSONDecodeError:
            pass
        pos = text.find("{", pos + 1)
    return None


def normalize_teacher_completion(domain: str, text: str) -> str:
    """Normalize unconstrained teacher output to match production JSON/schema constraints.

    - ``describer_json`` (``Constraint::Json``, thinking=off): strip markdown fences and
      surrounding prose, validate ``{...}`` with ``json.loads`` / ``JSONDecoder``, and return
      a clean JSON object starting with ``{``.
    - ``h3_expand`` (``Constraint::JsonSchema(h3_expand_t2i_schema())``, ``compile_compact``,
      thinking=on): preserve any ``<think>...</think>`` (or prompt-opened ``... </think>``)
      prefix verbatim, strip markdown fences from the remainder, parse ``{...}``, and when valid
      with ``expanded_caption`` and ``aspect_ratio`` re-serialize compactly with
      ``separators=(",", ":")`` in schema property order.
    - Falls back cleanly to fence-stripped text without raising if JSON parsing fails.
    """
    if domain == "describer_json":
        stripped = _strip_markdown_fences(text)
        extracted = _extract_first_json_object(stripped)
        if extracted is not None:
            _obj, raw_json = extracted
            # Re-verify with json.loads as an explicit dict check.
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return raw_json
        return stripped

    if domain == "h3_expand":
        close_tag = "</think>"
        if close_tag in text:
            end_idx = text.find(close_tag) + len(close_tag)
            think_prefix = text[:end_idx]
            remainder = text[end_idx:]
        else:
            think_prefix = ""
            remainder = text

        stripped = _strip_markdown_fences(remainder)
        extracted = _extract_first_json_object(stripped)
        if extracted is not None:
            obj, _raw_json = extracted
            if (
                "expanded_caption" in obj
                and "aspect_ratio" in obj
                and isinstance(obj["expanded_caption"], str)
                and isinstance(obj["aspect_ratio"], str)
            ):
                compact_obj = {
                    "expanded_caption": obj["expanded_caption"],
                    "aspect_ratio": obj["aspect_ratio"],
                }
                compact_json = json.dumps(compact_obj, ensure_ascii=False, separators=(",", ":"))
                return f"{think_prefix}{compact_json}"
        return f"{think_prefix}{stripped}"

    return text


def _normalize_text_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = _normalize_text_for_overlap(text).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def verify_prompt_corpus_disjoint(
    training_prompts: Sequence[Mapping[str, Any]],
    extra_eval_texts: Sequence[str] = (),
    *,
    max_ngram_jaccard: float = 0.25,
) -> dict[str, Any]:
    """Ensure ZERO overlap with eval prompts and ZERO MiniMax-H3-Image-PE contamination."""
    eval_corpus = [*RESERVED_EVAL_PHRASES, *extra_eval_texts]
    eval_norm = [_normalize_text_for_overlap(t) for t in eval_corpus if t.strip()]
    eval_grams = [_word_ngrams(t, 4) for t in eval_norm]

    seen_ids: set[str] = set()
    seen_user_norm: set[str] = set()
    for record in training_prompts:
        pid = str(record.get("id") or "")
        if not pid or pid in seen_ids:
            raise PromptDisjointnessError(f"missing or duplicate training prompt id: {pid!r}")
        seen_ids.add(pid)
        messages = record.get("messages") or []
        combined = " ".join(str(m.get("content") or "") for m in messages)
        combined_lower = combined.lower()
        for forbidden in FORBIDDEN_SOURCE_PATTERNS:
            if forbidden in combined_lower:
                raise LicenseComplianceError(
                    f"training prompt {pid!r} contains forbidden MiniMax/license token {forbidden!r}"
                )
        user_text = " ".join(
            str(m.get("content") or "") for m in messages if m.get("role") == "user"
        )
        user_norm = _normalize_text_for_overlap(user_text)
        if user_norm in seen_user_norm:
            raise PromptDisjointnessError(f"duplicate user prompt content in {pid!r}")
        seen_user_norm.add(user_norm)

        train_grams = _word_ngrams(user_norm, 4)
        for ev_norm, ev_g in zip(eval_norm, eval_grams):
            if ev_norm and (ev_norm in user_norm or user_norm in ev_norm):
                raise PromptDisjointnessError(
                    f"training prompt {pid!r} overlaps reserved eval prompt: {ev_norm!r}"
                )
            if train_grams and ev_g:
                inter = len(train_grams & ev_g)
                union = len(train_grams | ev_g)
                jaccard = inter / union if union else 0.0
                if jaccard > max_ngram_jaccard:
                    raise PromptDisjointnessError(
                        f"training prompt {pid!r} has 4-gram Jaccard {jaccard:.3f} > "
                        f"{max_ngram_jaccard} against eval prompt {ev_norm!r}"
                    )

    return {
        "training_prompt_count": len(training_prompts),
        "eval_phrases_checked": len(eval_norm),
        "disjoint": True,
        "minimax_clean": True,
    }


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra Reference (for weights-free / torch-free CI tests)
# ---------------------------------------------------------------------------


def position_loss_weights(num_draft_positions: int, decay: float = 0.85) -> list[float]:
    """Normalized decaying weights ``gamma^pos`` emphasizing early accepted-prefix positions."""
    if num_draft_positions <= 0:
        raise ValueError("num_draft_positions must be > 0")
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    raw = [decay**i for i in range(num_draft_positions)]
    total = sum(raw)
    return [w / total for w in raw]


def pure_rms_norm(vec: Sequence[float], weight: Sequence[float], eps: float) -> list[float]:
    """Exact float32-equivalent RMSNorm over one hidden vector."""
    mean_sq = sum(x * x for x in vec) / len(vec)
    inv = 1.0 / math.sqrt(mean_sq + eps)
    return [x * inv * w for x, w in zip(vec, weight)]


def pure_neox_rope(vec: Sequence[float], pos: int, rope_theta: float) -> list[float]:
    """Exact NeoX half-split RoPE for a single head vector at integer ``pos``."""
    d = len(vec)
    half = d // 2
    out = [0.0] * d
    for i in range(half):
        inv_freq = 1.0 / (rope_theta ** (2.0 * i / d))
        angle = pos * inv_freq
        c, s = math.cos(angle), math.sin(angle)
        x1, x2 = vec[i], vec[i + half]
        out[i] = x1 * c - x2 * s
        out[i + half] = x2 * c + x1 * s
    return out


def pure_dynamic_convolve(
    hidden: Sequence[Sequence[float]],
    dyn: Sequence[Sequence[Sequence[float]]],
    base: Sequence[Sequence[float]],
    group_size: int,
) -> list[list[float]]:
    """Pure-Python reference for DFlash2 grouped causal dynamic convolution.

    ``hidden``: ``[T, H]``, ``dyn``: ``[T, K_conv, G]``, ``base``: ``[K_conv, H]``.
    Computes ``out[t, c] = sum_{o=0..K_conv-1} (base[o, c] + dyn[t, o, c // group_size]) * u[t-o, c]``
    with zero padding for ``t - o < 0``.
    """
    t_len = len(hidden)
    h_dim = len(hidden[0])
    k_conv = len(base)
    out = [[0.0] * h_dim for _ in range(t_len)]
    for t in range(t_len):
        for c in range(h_dim):
            g = c // group_size
            acc = 0.0
            for o in range(k_conv):
                if t - o >= 0:
                    w = base[o][c] + dyn[t][o][g]
                    acc += w * hidden[t - o][c]
            out[t][c] = acc
    return out


def pure_dflash2_attention_mask(
    ctx_len: int,
    blk_len: int,
    *,
    sliding_window: int | None,
    causal: bool,
) -> list[list[bool]]:
    """Exact visibility mask ``[blk_len, ctx_len + blk_len]`` matching mlx-llm & candle-llm."""
    total_k = ctx_len + blk_len
    mask: list[list[bool]] = []
    for i in range(blk_len):
        row: list[bool] = []
        for j in range(total_k):
            if j < ctx_len:
                dist = i + ctx_len - j
                visible = sliding_window is None or dist < sliding_window
            else:
                blk_j = j - ctx_len
                visible = (not causal) or (blk_j <= i)
            row.append(visible)
        mask.append(row)
    return mask


def pure_lora_merge(
    base_w: Sequence[Sequence[float]],
    lora_a: Sequence[Sequence[float]],
    lora_b: Sequence[Sequence[float]],
    alpha: float,
) -> list[list[float]]:
    """Exact ``W_merged = W + (alpha / rank) * (B @ A)`` for pure-Python merge verification."""
    out_dim = len(base_w)
    in_dim = len(base_w[0])
    rank = len(lora_a)
    scale = alpha / rank
    merged = [[0.0] * in_dim for _ in range(out_dim)]
    for o in range(out_dim):
        for i in range(in_dim):
            delta = sum(lora_b[o][r] * lora_a[r][i] for r in range(rank))
            merged[o][i] = base_w[o][i] + scale * delta
    return merged


# ---------------------------------------------------------------------------
# PyTorch DFlash2 Model, LoRA Wrapper, Merge & Distillation (lazy torch import)
# ---------------------------------------------------------------------------


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise DistillError(
            "PyTorch is required for DFlash2 model execution/distillation; "
            "run via the locked CUDA Python environment (`uv sync --locked --script "
            "scripts/release/gemma4_reference.py`)."
        ) from exc
    return torch, nn, F


def build_torch_dflash2_classes():
    """Construct PyTorch DFlash2 & LoRA classes lazily so module import stays torch-free."""
    torch, nn, F = _require_torch()

    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x_f * inv * weight.float()).to(x.dtype)

    def apply_neox_rope(
        x: torch.Tensor,
        positions: torch.Tensor,
        head_dim: int,
        rope_theta: float,
    ) -> torch.Tensor:
        """Apply NeoX half-split RoPE to ``x`` of shape ``[B, T, Heads, D]``."""
        half = head_dim // 2
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
        )
        # positions: [T] or [B, T] -> [B, T, 1, half]
        pos_f = positions.to(device=x.device, dtype=torch.float32)
        if pos_f.ndim == 1:
            pos_f = pos_f.unsqueeze(0)
        freqs = pos_f.unsqueeze(-1) * inv_freq.view(1, 1, half)
        cos = freqs.cos().unsqueeze(2)
        sin = freqs.sin().unsqueeze(2)
        x_f = x.float()
        x1 = x_f[..., :half]
        x2 = x_f[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(x.dtype)

    def grouped_dynamic_convolve(
        hidden: torch.Tensor,
        dynamic: torch.Tensor,
        base_kernel: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        """Exact float32-accumulated grouped causal dynamic convolution.

        ``hidden``: ``[B, T, H]``
        ``dynamic``: ``[B, T, K_conv, G]``
        ``base_kernel``: ``[K_conv, H]``
        """
        bsz, t_len, h_dim = hidden.shape
        k_conv = base_kernel.shape[0]
        groups = h_dim // group_size
        u = hidden.float().view(bsz, t_len, groups, group_size)
        base = base_kernel.float().view(k_conv, 1, 1, groups, group_size)
        dyn = dynamic.float().view(bsz, t_len, k_conv, groups, 1)
        out = torch.zeros_like(u)
        for offset in range(k_conv):
            if offset == 0:
                shifted = u
            elif offset >= t_len:
                shifted = torch.zeros_like(u)
            else:
                pad = torch.zeros((bsz, offset, groups, group_size), device=u.device, dtype=u.dtype)
                shifted = torch.cat((pad, u[:, : t_len - offset]), dim=1)
            weight = base[offset] + dyn[:, :, offset]
            out = out + weight * shifted
        return out.view(bsz, t_len, h_dim).to(hidden.dtype)

    class GroupedDynamicCausalConv(nn.Module):
        def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.kernel_size = kernel_size
            self.group_size = group_size
            self.groups = hidden_size // group_size
            self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
            self.kernel_projection = nn.Linear(
                hidden_size, 2 * kernel_size * self.groups, bias=False
            )

        def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, t_len, _ = hidden.shape
            dyn = self.kernel_projection(hidden).view(
                bsz, t_len, 2, self.kernel_size, self.groups
            )
            prepared = grouped_dynamic_convolve(
                hidden, dyn[:, :, 0], self.base_kernel[0], self.group_size
            )
            return prepared, dyn

        def finish(self, hidden: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
            return grouped_dynamic_convolve(
                hidden, dyn[:, :, 1], self.base_kernel[1], self.group_size
            )

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return rms_norm(x, self.weight, self.eps)

    class DFlash2Attention(nn.Module):
        def __init__(self, cfg: ParsedDFlash2Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.num_heads = cfg.num_attention_heads
            self.num_kv_heads = cfg.num_key_value_heads
            self.head_dim = cfg.head_dim
            self.eps = cfg.rms_norm_eps
            self.rope_theta = cfg.rope_theta
            self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
            self.q_norm = RMSNorm(self.head_dim, self.eps)
            self.k_norm = RMSNorm(self.head_dim, self.eps)

        def project_kv(
            self, x: torch.Tensor, positions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, seq_len, _ = x.shape
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            k = self.k_norm(k)
            k = apply_neox_rope(k, positions, self.head_dim, self.rope_theta)
            k = k.transpose(1, 2).contiguous()
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = v.transpose(1, 2).contiguous()
            return k, v

        def forward(
            self,
            h: torch.Tensor,
            ctx_kv: tuple[torch.Tensor, torch.Tensor] | None,
            blk_positions: torch.Tensor,
            attn_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            bsz, t_len, _ = h.shape
            q = self.q_proj(h).view(bsz, t_len, self.num_heads, self.head_dim)
            q = self.q_norm(q)
            q = apply_neox_rope(q, blk_positions, self.head_dim, self.rope_theta)
            q = q.transpose(1, 2).contiguous()
            k_blk, v_blk = self.project_kv(h, blk_positions)
            if ctx_kv is not None:
                k = torch.cat((ctx_kv[0], k_blk), dim=2)
                v = torch.cat((ctx_kv[1], v_blk), dim=2)
            else:
                k, v = k_blk, v_blk

            if self.num_heads != self.num_kv_heads:
                repeat = self.num_heads // self.num_kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)

            scale = self.head_dim ** -0.5
            attn_mask_q = (
                attn_mask.to(dtype=q.dtype)
                if attn_mask is not None and attn_mask.dtype != q.dtype
                else attn_mask
            )
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask_q, is_causal=False, scale=scale
            )
            attn = attn.transpose(1, 2).contiguous().view(bsz, t_len, self.num_heads * self.head_dim)
            return self.o_proj(attn)

    class DFlash2MLP(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    class DFlash2DecoderLayer(nn.Module):
        def __init__(self, cfg: ParsedDFlash2Config) -> None:
            super().__init__()
            self.eps = cfg.rms_norm_eps
            self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.self_attn = DFlash2Attention(cfg)
            self.mlp = DFlash2MLP(cfg.hidden_size, cfg.intermediate_size)
            self.attention_conv = GroupedDynamicCausalConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )
            self.mlp_conv = GroupedDynamicCausalConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )

        def forward(
            self,
            x: torch.Tensor,
            ctx_kv: tuple[torch.Tensor, torch.Tensor] | None,
            blk_positions: torch.Tensor,
            attn_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            normed = self.input_layernorm(x)
            h, dyn = self.attention_conv.prepare(normed)
            attn = self.self_attn(h, ctx_kv, blk_positions, attn_mask)
            x = x + self.attention_conv.finish(attn, dyn)

            normed = self.post_attention_layernorm(x)
            h, dyn = self.mlp_conv.prepare(normed)
            mlp_out = self.mlp(h)
            x = x + self.mlp_conv.finish(mlp_out, dyn)
            return x

    class CandidateSelector(nn.Module):
        def __init__(self, hidden_size: int, vocab_size: int, rank: int) -> None:
            super().__init__()
            self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
            self.predecessor_codebook = nn.Parameter(torch.zeros(vocab_size, rank))
            self.successor_codebook = nn.Parameter(torch.zeros(vocab_size, rank))

        def build_lattice(
            self,
            candidate_ids: torch.Tensor,
            unary_logits: torch.Tensor,
            hidden_states: torch.Tensor,
            anchor_token_ids: torch.Tensor,
        ) -> torch.Tensor:
            """Score ``[B, n, K, K]`` predecessor->successor edges matching mlx-llm & candle-llm."""
            bsz, n_rows, k_cand = candidate_ids.shape
            anchor_row = anchor_token_ids.view(bsz, 1, 1).expand(bsz, 1, k_cand)
            if n_rows > 1:
                senders = torch.cat((anchor_row, candidate_ids[:, :-1, :]), dim=1)
            else:
                senders = anchor_row
            h_sel = self.hidden_projection(hidden_states).float().unsqueeze(2)  # [B, n, 1, R]
            pred = self.predecessor_codebook[senders].float()  # [B, n, K, R]
            succ = self.successor_codebook[candidate_ids].float()  # [B, n, K, R]
            edges = torch.matmul(pred * h_sel, succ.transpose(-1, -2))  # [B, n, K, K]
            return unary_logits.float().unsqueeze(2) + edges

        def score_gold_predecessors(
            self,
            candidate_ids: torch.Tensor,
            unary_logits: torch.Tensor,
            hidden_states: torch.Tensor,
            predecessor_ids: torch.Tensor,
        ) -> torch.Tensor:
            """Score ``[B, n, K]`` candidate logits conditioned on ground-truth predecessor tokens."""
            h_sel = self.hidden_projection(hidden_states).float()  # [B, n, R]
            pred = self.predecessor_codebook[predecessor_ids].float()  # [B, n, R]
            succ = self.successor_codebook[candidate_ids].float()  # [B, n, K, R]
            weighted = (pred * h_sel).unsqueeze(2)  # [B, n, 1, R]
            edges = torch.matmul(weighted, succ.transpose(-1, -2)).squeeze(2)  # [B, n, K]
            return unary_logits.float() + edges

    class DFlash2DraftModel(nn.Module):
        """Exact PyTorch DFlash2 model whose ``state_dict()`` matches ``BlockDraftConfig``."""

        def __init__(self, cfg: ParsedDFlash2Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.fc = nn.Linear(cfg.tap_width, cfg.hidden_size, bias=False)
            self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.layers = nn.ModuleList(
                [DFlash2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
            )
            self.candidate_selector = CandidateSelector(
                cfg.hidden_size, cfg.vocab_size, cfg.selector_rank
            )

        def project_context(self, taps: torch.Tensor) -> torch.Tensor:
            """Project concatenated target taps ``[B, C, N_tap*H]`` -> ``[B, C, H]``."""
            return self.hidden_norm(self.fc(taps))

        def build_attention_mask(
            self,
            ctx_len: int,
            blk_len: int,
            *,
            device: torch.device,
            dtype: torch.dtype,
            ctx_positions: torch.Tensor | None = None,
            blk_positions: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            """Additive ``[1, 1, T, C+T]`` mask (``0`` visible, ``-inf`` masked)."""
            window = self.cfg.sliding_window
            if ctx_positions is None:
                ctx_positions = torch.arange(ctx_len, device=device, dtype=torch.long)
            if blk_positions is None:
                blk_positions = torch.arange(
                    ctx_len, ctx_len + blk_len, device=device, dtype=torch.long
                )

            if ctx_len > 0:
                diff = blk_positions[:, None] - ctx_positions[None, :]
                ctx_ok = (diff >= 0) if window is None else ((diff >= 0) & (diff < window))
            else:
                ctx_ok = torch.ones((blk_len, 0), device=device, dtype=torch.bool)

            if self.cfg.causal:
                idx = torch.arange(blk_len, device=device)
                blk_ok = idx[None, :] <= idx[:, None]
            else:
                blk_ok = torch.ones((blk_len, blk_len), device=device, dtype=torch.bool)

            keep = torch.cat((ctx_ok, blk_ok), dim=1)
            if bool(keep.all()):
                return None
            mask = torch.zeros((1, 1, blk_len, ctx_len + blk_len), device=device, dtype=dtype)
            mask.masked_fill_(~keep.view(1, 1, blk_len, ctx_len + blk_len), float("-inf"))
            return mask

        def forward_block(
            self,
            taps: torch.Tensor,
            block_embeds: torch.Tensor,
            *,
            ctx_positions: torch.Tensor | None = None,
            blk_positions: torch.Tensor | None = None,
            return_all_rows: bool = False,
        ) -> torch.Tensor:
            """Run one DFlash2 block forward pass.

            Returns normalized draft rows ``[B, T-1, H]`` (or ``[B, T, H]`` if ``return_all_rows``).
            """
            bsz, ctx_len, _ = taps.shape
            _, blk_len, _ = block_embeds.shape
            device = block_embeds.device
            if ctx_positions is None:
                ctx_positions = torch.arange(ctx_len, device=device, dtype=torch.long)
            if blk_positions is None:
                blk_positions = torch.arange(
                    ctx_len, ctx_len + blk_len, device=device, dtype=torch.long
                )

            ctx_x = self.project_context(taps) if ctx_len > 0 else None
            attn_mask = self.build_attention_mask(
                ctx_len,
                blk_len,
                device=device,
                dtype=block_embeds.dtype,
                ctx_positions=ctx_positions,
                blk_positions=blk_positions,
            )

            x = block_embeds
            if self.cfg.input_embedding_scale != 1.0:
                x = (x.float() * self.cfg.input_embedding_scale).to(block_embeds.dtype)

            for layer in self.layers:
                ctx_kv = (
                    layer.self_attn.project_kv(ctx_x, ctx_positions) if ctx_x is not None else None
                )
                x = layer(x, ctx_kv, blk_positions, attn_mask)

            if return_all_rows:
                return self.norm(x)
            return self.norm(x[:, 1:, :])

        def transform_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
            logits = raw_logits.float()
            if self.cfg.output_multiplier != 1.0:
                logits = logits * self.cfg.output_multiplier
            if self.cfg.final_logit_softcapping is not None:
                cap = self.cfg.final_logit_softcapping
                logits = torch.tanh(logits / cap) * cap
            return logits

        def to_strict_state_dict(self) -> dict[str, torch.Tensor]:
            """Return state dict with exact Rust ``BlockDraftConfig`` names (no ``.weight`` drift)."""
            # Parameter names in PyTorch nn.Parameter / nn.Linear already match 1-to-1!
            return {k: v.detach().to(torch.bfloat16).contiguous() for k, v in self.state_dict().items()}

        def load_strict_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
            expected_keys = {name for name, _ in expected_dflash2_tensors(self.cfg)}
            got_keys = set(state_dict.keys())
            if got_keys != expected_keys:
                missing = sorted(expected_keys - got_keys)
                extra = sorted(got_keys - expected_keys)
                raise ContractValidationError(
                    f"state_dict key mismatch: missing={missing}, extra={extra}"
                )
            self.load_state_dict(dict(state_dict), strict=True)

    class LoRALinear(nn.Module):
        """Low-rank adapter wrapper over a bias-free ``nn.Linear`` that merges cleanly to BF16."""

        def __init__(
            self,
            base: nn.Linear,
            rank: int,
            alpha: float,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if base.bias is not None:
                raise ContractValidationError("DFlash2 projections must be bias-free")
            if rank <= 0:
                raise ValueError(f"LoRA rank must be > 0, got {rank}")
            self.base = base
            self.base.weight.requires_grad_(False)
            self.rank = rank
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(rank)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

            in_features = base.in_features
            out_features = base.out_features
            device = base.weight.device
            self.lora_A = nn.Parameter(
                torch.empty((rank, in_features), device=device, dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((out_features, rank), device=device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_in = self.dropout(x).float()
            delta = F.linear(F.linear(lora_in, self.lora_A), self.lora_B) * self.scaling
            return (base_out.float() + delta).to(base_out.dtype)

        @torch.no_grad()
        def merge_to_linear(self, *, dtype: torch.dtype | None = None) -> nn.Linear:
            """Fold ``(alpha / rank) * (B @ A)`` into a plain ``nn.Linear`` with zero LoRA keys."""
            target_dtype = dtype if dtype is not None else self.base.weight.dtype
            merged_w = (
                self.base.weight.detach().float()
                + self.scaling * torch.matmul(self.lora_B.detach().float(), self.lora_A.detach().float())
            ).to(target_dtype)
            linear = nn.Linear(
                self.base.in_features,
                self.base.out_features,
                bias=False,
                device=self.base.weight.device,
                dtype=target_dtype,
            )
            linear.weight.copy_(merged_w)
            return linear

    def inject_lora(
        model: DFlash2DraftModel,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.0,
        target_suffixes: Sequence[str] = DEFAULT_LORA_TARGET_SUFFIXES,
    ) -> list[str]:
        """Freeze base parameters and wrap matching ``nn.Linear`` submodules in ``LoRALinear``."""
        for p in model.parameters():
            p.requires_grad_(False)
        wrapped: list[str] = []
        suffix_set = set(target_suffixes)

        def _replace(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, nn.Linear) and child_name in suffix_set:
                    setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                    wrapped.append(full_name)
                else:
                    _replace(child, full_name)

        _replace(model, "")
        if not wrapped:
            raise DistillError(f"no modules matched LoRA target suffixes {sorted(suffix_set)}")
        return wrapped

    def merge_lora_weights(
        model: DFlash2DraftModel,
        *,
        dtype: torch.dtype | None = None,
    ) -> int:
        """Replace every ``LoRALinear`` with its merged plain ``nn.Linear`` in place."""
        merged_count = 0

        def _merge(parent: nn.Module) -> None:
            nonlocal merged_count
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, child_name, child.merge_to_linear(dtype=dtype))
                    merged_count += 1
                else:
                    _merge(child)

        _merge(model)
        # Verify zero LoRA keys remain.
        leftover = [k for k in model.state_dict() if "lora_" in k or ".base." in k]
        if leftover:
            raise ContractValidationError(f"unmerged LoRA tensors remained: {leftover}")
        return merged_count

    return {
        "torch": torch,
        "nn": nn,
        "F": F,
        "rms_norm": rms_norm,
        "apply_neox_rope": apply_neox_rope,
        "grouped_dynamic_convolve": grouped_dynamic_convolve,
        "GroupedDynamicCausalConv": GroupedDynamicCausalConv,
        "DFlash2Attention": DFlash2Attention,
        "DFlash2MLP": DFlash2MLP,
        "DFlash2DecoderLayer": DFlash2DecoderLayer,
        "CandidateSelector": CandidateSelector,
        "DFlash2DraftModel": DFlash2DraftModel,
        "LoRALinear": LoRALinear,
        "inject_lora": inject_lora,
        "merge_lora_weights": merge_lora_weights,
    }


def _read_snapshot_source_revision(snapshot_dir: Path) -> str | None:
    """Return ``source_revision`` from ``snapshot_dir/SOURCE_REVISION.json`` if present."""
    src_rev_path = Path(snapshot_dir) / "SOURCE_REVISION.json"
    if not src_rev_path.is_file():
        return None
    try:
        data = json.loads(src_rev_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rev = data.get("source_revision")
    return rev if isinstance(rev, str) and rev.strip() else None


def export_dflash2_checkpoint(
    model: Any,
    raw_config: Mapping[str, Any],
    output_dir: Path,
    *,
    target_family: str = "qwen35",
    target_spec: Mapping[str, Any] | None = None,
    teacher_repo: str | None = None,
    teacher_revision: str | None = None,
    base_draft_repo: str | None = None,
    base_draft_revision: str | None = None,
    training_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export merged BF16 DFlash2 checkpoint with Apache-2.0 LICENSE, SOURCE_REVISION.json, and strict contract check."""
    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state = model.to_strict_state_dict()
    # Ensure CPU contiguous BF16 tensors before writing safetensors.
    cpu_state = {k: v.detach().to(device="cpu", dtype=v.dtype).contiguous() for k, v in state.items()}

    config_out = dict(raw_config)
    config_out["dtype"] = "bfloat16"
    (output_dir / "config.json").write_text(
        json.dumps(config_out, indent=2) + "\n", encoding="utf-8"
    )
    save_file(cpu_state, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    (output_dir / "LICENSE").write_text(apache2_license_text(), encoding="utf-8")

    mode_label = (
        str(training_summary.get("mode"))
        if training_summary and training_summary.get("mode")
        else ("lora" if base_draft_repo else "from-scratch")
    )
    resolved_teacher_repo = teacher_repo or "unknown"
    commit_sha = os.environ.get("GITHUB_SHA", "")
    workflow_run = ""
    if os.environ.get("GITHUB_RUN_ID"):
        workflow_run = (
            f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
            f"{os.environ.get('GITHUB_REPOSITORY', 'SceneWorks/inference')}/"
            f"actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
        )
    source_record: dict[str, Any] = {
        "source_repo": resolved_teacher_repo,
        "source_revision": teacher_revision,
        "teacher_repo": resolved_teacher_repo,
        "teacher_revision": teacher_revision,
        "base_draft_repo": base_draft_repo,
        "base_draft_revision": base_draft_revision,
        "init_mode": mode_label,
        "target_family": target_family,
        "license": "Apache-2.0",
        "storage": "bf16",
        "producer": "SceneWorks/inference scripts/release/dflash2_distill.py",
        "producer_revision": commit_sha,
        "workflow_run": workflow_run,
    }
    (output_dir / "SOURCE_REVISION.json").write_text(
        json.dumps(source_record, indent=2) + "\n", encoding="utf-8"
    )

    summary_lines = ""
    if training_summary:
        summary_lines = (
            "\n## Distillation Summary\n\n```json\n"
            + json.dumps(training_summary, indent=2)
            + "\n```\n"
        )
    teacher_rev_suffix = f" @ `{teacher_revision}`" if teacher_revision else ""
    if base_draft_repo:
        base_rev_suffix = f" @ `{base_draft_revision}`" if base_draft_revision else ""
        base_line = f"- Base draft: `{base_draft_repo}`{base_rev_suffix} (Apache-2.0)\n"
    else:
        base_line = "- Base draft: none (initialized from scratch, Apache-2.0)\n"
    if mode_label == "lora":
        weights_note = "draft-only LoRA merged cleanly into BF16 draft weights"
    else:
        weights_note = "draft-only from-scratch training exported to BF16 draft weights"
    readme = (
        "---\n"
        "license: apache-2.0\n"
        "tags:\n"
        "- speculative-decoding\n"
        "- dflash2\n"
        "- sceneworks\n"
        "---\n\n"
        "# SceneWorks Domain-Adapted DFlash2 Draft\n\n"
        "Domain-adapted DFlash2 block-draft checkpoint distilled for SceneWorks's structured JSON\n"
        "describer (`describer_json`) and abliterated H3 prompt expansion (`h3_expand`) workloads.\n\n"
        "## Provenance & License\n\n"
        f"- Teacher: `{resolved_teacher_repo}`{teacher_rev_suffix} (Apache-2.0)\n"
        f"{base_line}"
        f"- Init mode: `{mode_label}`\n"
        f"- Target family: `{target_family}`\n"
        "- License: Apache-2.0 (zero MiniMax-H3-Image-PE weights, prompts, or outputs used)\n"
        f"- Target weights modified: none ({weights_note})\n"
        "- Exact machine-readable provenance: `SOURCE_REVISION.json`\n"
        f"{summary_lines}"
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    return validate_exported_checkpoint(
        output_dir, target_family=target_family, target_spec=target_spec, require_license=True
    )


# ---------------------------------------------------------------------------
# Phase 1: Teacher Completion & 5-Layer Tapped Hidden State Extraction (CUDA)
# ---------------------------------------------------------------------------


def _locate_decoder_layers_and_io(teacher_model: Any) -> tuple[Any, Any, Any]:
    """Locate ``(layers_module_list, embed_tokens_weight, lm_head_weight)`` on Qwen3.8/Qwen4."""
    inner = teacher_model
    if hasattr(inner, "model"):
        inner = inner.model
    if hasattr(inner, "language_model"):
        lm = inner.language_model
        layers = lm.layers if hasattr(lm, "layers") else lm.model.layers
        embed = lm.embed_tokens if hasattr(lm, "embed_tokens") else lm.model.embed_tokens
    else:
        layers = inner.layers
        embed = inner.embed_tokens
    lm_head = teacher_model.lm_head if hasattr(teacher_model, "lm_head") else teacher_model.get_output_embeddings()
    return layers, embed.weight.detach(), lm_head.weight.detach()


def _select_teacher_tap_hooks(
    layers: Sequence[Any],
    *,
    target_family: str,
    target_layer_ids: Sequence[int],
) -> list[tuple[int, Any, str]]:
    """Return ``[(target_layer_id, module, hook_kind)]`` for teacher hidden-state extraction.

    - ``qwen35``: post-hook on ``layers[tid]`` captures the layer's output hidden state ``[B, T, H]``.
    - ``qwen4``: post-hook on ``layers[tid + 1].attn_hyper_connection`` captures ``out[0]``
      (``mixed_input``, shape ``[B, T, H]``) — the collapsed residual stream entering layer
      ``tid + 1``'s attention / linear-attention mixer after PLE and hyper-connection mixing,
      matching SGLang ``_attn_mix``, ``generate_tiny_dflash2.py``, and
      ``core_llm::BlockDraftFamily::Qwen4``.
    """
    specs: list[tuple[int, Any, str]] = []
    if target_family == "qwen4":
        for tid in target_layer_ids:
            h_idx = tid + 1
            if h_idx < 0 or h_idx >= len(layers):
                raise ContractValidationError(
                    f"qwen4 target_layer_id {tid} requires layer {h_idx}, "
                    f"but teacher has {len(layers)} layers"
                )
            layer = layers[h_idx]
            if not hasattr(layer, "attn_hyper_connection"):
                raise ContractValidationError(
                    f"qwen4 teacher layer {h_idx} has no `attn_hyper_connection` module "
                    "for collapsed tap hook"
                )
            specs.append((tid, layer.attn_hyper_connection, "post_collapsed"))
    else:
        for tid in target_layer_ids:
            if tid < 0 or tid >= len(layers):
                raise ContractValidationError(
                    f"target_layer_id {tid} out of range for teacher with {len(layers)} layers"
                )
            specs.append((tid, layers[tid], "post"))
    return specs


def _register_teacher_tap_hooks(
    layers: Sequence[Any],
    *,
    target_family: str,
    target_layer_ids: Sequence[int],
    captured: dict[int, Any],
) -> list[Any]:
    """Attach hooks that capture BF16 ``[B, T, H]`` teacher taps onto CPU."""
    torch, _, _ = _require_torch()
    handles = []
    for tid, module, kind in _select_teacher_tap_hooks(
        layers, target_family=target_family, target_layer_ids=target_layer_ids
    ):
        if kind == "post_collapsed":
            def _post_collapsed_hook(_mod: Any, _inp: Any, out: Any, _tid: int = tid) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if h.ndim != 3:
                    raise ContractValidationError(
                        f"expected collapsed 3D [B, T, H] tap at layer {_tid + 1} "
                        f"attn_hyper_connection, got shape {tuple(h.shape)}"
                    )
                if (
                    isinstance(out, tuple)
                    and len(out) >= 2
                    and getattr(out[1], "ndim", None) == 3
                    and int(h.shape[-1]) >= int(out[1].shape[-1])
                ):
                    raise ContractValidationError(
                        f"expected collapsed [B, T, H] mixed_input narrower than hyper_input at "
                        f"layer {_tid + 1} attn_hyper_connection, got {tuple(h.shape)} vs "
                        f"{tuple(out[1].shape)}"
                    )
                captured[_tid] = h.detach().to(device="cpu", dtype=torch.bfloat16)

            handles.append(module.register_forward_hook(_post_collapsed_hook))
        else:
            def _post_hook(_mod: Any, _inp: Any, out: Any, _tid: int = tid) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[_tid] = h.detach().to(device="cpu", dtype=torch.bfloat16)

            handles.append(module.register_forward_hook(_post_hook))
    return handles


def _load_teacher_model(
    teacher_snapshot: Path,
    *,
    target_family: str,
    device: str,
) -> Any:
    """Load the BF16 teacher model; Qwen4 reuses ``qwen4_reference.load``'s MappedRows mmap loader."""
    torch, _, _ = _require_torch()
    teacher_snapshot = Path(teacher_snapshot)
    os.environ["USE_HUB_KERNELS"] = "NO"
    if target_family == "qwen4":
        from scripts.release import qwen4_reference

        print(
            f"[extract] loading Qwen4 BF16 teacher from {teacher_snapshot} via "
            f"qwen4_reference.load (MappedRows mmap n-gram table) on {device}",
            flush=True,
        )
        return qwen4_reference.load(teacher_snapshot, device)

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cfg_raw = json.loads((teacher_snapshot / "config.json").read_text(encoding="utf-8"))
    archs = cfg_raw.get("architectures") or []
    is_vlm = any("ConditionalGeneration" in a or "VL" in a for a in archs)
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    print(
        f"[extract] loading BF16 teacher from {teacher_snapshot} via {loader.__name__} on {device}",
        flush=True,
    )
    return loader.from_pretrained(
        teacher_snapshot,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    ).eval()


def _collect_eos_token_ids(tokenizer: Any, teacher: Any) -> set[int]:
    """Collect all EOS token IDs declared on ``tokenizer`` or ``teacher.generation_config``."""
    eos_ids: set[int] = set()
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(teacher, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw, int) and not isinstance(raw, bool):
            eos_ids.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool):
                    eos_ids.add(item)
    return eos_ids


def _resolve_teacher_tokenizer_dir(teacher_snapshot: Path) -> Path:
    """Prefer ``tokenizer-compat/`` when present (Qwen4 ships a standard fast tokenizer there)."""
    compat = Path(teacher_snapshot) / "tokenizer-compat"
    return compat if (compat / "tokenizer.json").is_file() else Path(teacher_snapshot)


def _render_chat_prompt(tokenizer: Any, prompt: Mapping[str, Any]) -> str:
    chat_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return str(
            tokenizer.apply_chat_template(
                prompt["messages"],
                enable_thinking=bool(prompt.get("enable_thinking", False)),
                **chat_kwargs,
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(prompt["messages"], **chat_kwargs))


def extract_teacher_dataset(
    teacher_snapshot: Path,
    output_dir: Path,
    *,
    target_family: str = "qwen35",
    target_layer_ids: Sequence[int] = (5, 19, 33, 47, 61),
    domains: Sequence[str] = ("describer_json", "h3_expand"),
    max_prompts_per_domain: int = 64,
    max_new_tokens: int = 320,
    extract_batch_size: int = 8,
    teacher_top_k: int = 64,
    seed: int = 42,
    extra_eval_texts: Sequence[str] = (),
    teacher_license: str = "Apache-2.0",
    teacher_repo: str | None = None,
    teacher_revision: str | None = None,
) -> dict[str, Any]:
    """Extract constraint-normalized teacher completions, 5-layer taps, and top-K soft logits."""
    teacher_snapshot = Path(teacher_snapshot)
    validate_source_license(teacher_snapshot, teacher_license, role="teacher")
    prompts = build_training_prompts(domains=domains, max_prompts_per_domain=max_prompts_per_domain)
    disjoint_report = verify_prompt_corpus_disjoint(prompts, extra_eval_texts=extra_eval_texts)

    torch, _, _ = _require_torch()
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    os.environ["USE_HUB_KERNELS"] = "NO"
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_dir = _resolve_teacher_tokenizer_dir(teacher_snapshot)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=False)
    teacher = _load_teacher_model(teacher_snapshot, target_family=target_family, device=device)
    eos_ids = _collect_eos_token_ids(tokenizer, teacher)

    layers, embed_weight, lm_head_weight = _locate_decoder_layers_and_io(teacher)
    save_file(
        {
            "embed_tokens.weight": embed_weight.to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "lm_head.weight": lm_head_weight.to(device="cpu", dtype=torch.bfloat16).contiguous(),
        },
        str(output_dir / "target_io.safetensors"),
        metadata={"format": "pt"},
    )

    # Pre-render and group prompts with identical sampling/thinking settings for batched generate.
    effective_batch_size = 1 if target_family == "qwen4" else max(1, int(extract_batch_size))
    grouped_prompts: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for prompt in prompts:
        rendered = _render_chat_prompt(tokenizer, prompt)
        prompt_ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        key = (
            prompt["domain"],
            bool(prompt.get("enable_thinking", False)),
            bool(prompt.get("do_sample", True)),
            float(prompt.get("temperature", 0.6)),
            float(prompt.get("top_p", 0.9)),
            prompt.get("top_k"),
        )
        grouped_prompts.setdefault(key, []).append(
            {"prompt": prompt, "rendered": rendered, "prompt_ids": prompt_ids}
        )

    def _generate_batch(
        batch_items: Sequence[Mapping[str, Any]],
        *,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int | None,
    ) -> list[tuple[list[int], int | None]]:
        orig_padding_side = getattr(tokenizer, "padding_side", "right")
        orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
        pad_id = (
            orig_pad_token_id
            if isinstance(orig_pad_token_id, int) and not isinstance(orig_pad_token_id, bool)
            else (
                tokenizer.eos_token_id
                if isinstance(tokenizer.eos_token_id, int)
                and not isinstance(tokenizer.eos_token_id, bool)
                else (min(eos_ids) if eos_ids else 0)
            )
        )
        tokenizer.padding_side = "left"
        tokenizer.pad_token_id = pad_id
        try:
            if len(batch_items) > 1:
                encoded = tokenizer(
                    [it["rendered"] for it in batch_items],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
            else:
                encoded = tokenizer(
                    batch_items[0]["rendered"],
                    return_tensors="pt",
                    add_special_tokens=False,
                )
            input_ids = encoded["input_ids"].to(device)
            padded_prompt_len = int(input_ids.shape[1])
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
            }
            if len(batch_items) > 1 and "attention_mask" in encoded:
                gen_kwargs["attention_mask"] = encoded["attention_mask"].to(device)
            elif "attention_mask" in encoded:
                gen_kwargs["attention_mask"] = encoded["attention_mask"].to(device)
            if do_sample:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                if top_k is not None:
                    gen_kwargs["top_k"] = int(top_k)
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                gen_ids = teacher.generate(**gen_kwargs)

            results: list[tuple[list[int], int | None]] = []
            for row_idx in range(len(batch_items)):
                comp_tokens = [int(t) for t in gen_ids[row_idx, padded_prompt_len:].tolist()]
                emitted_eos_id: int | None = None
                raw_comp: list[int] = comp_tokens
                for k_idx, tok in enumerate(comp_tokens):
                    if tok in eos_ids:
                        emitted_eos_id = tok
                        raw_comp = comp_tokens[:k_idx]
                        break
                if emitted_eos_id is None and pad_id not in eos_ids:
                    while raw_comp and raw_comp[-1] == pad_id:
                        raw_comp.pop()
                results.append((raw_comp, emitted_eos_id))
            return results
        except (RuntimeError, ValueError, TypeError) as exc:
            if len(batch_items) <= 1:
                raise
            print(
                f"[extract] batched generate (size={len(batch_items)}) fell back to batch_size=1: {exc}",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fallback_results: list[tuple[list[int], int | None]] = []
            for item in batch_items:
                fallback_results.extend(
                    _generate_batch(
                        [item],
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                    )
                )
            return fallback_results
        finally:
            tokenizer.padding_side = orig_padding_side
            tokenizer.pad_token_id = orig_pad_token_id

    manifest_samples: list[dict[str, Any]] = []
    t0 = time.monotonic()
    extracted_count = 0
    for key, items in grouped_prompts.items():
        _domain, _enable_thinking, do_sample, temperature, top_p, top_k = key
        for batch_start in range(0, len(items), effective_batch_size):
            batch_items = items[batch_start : batch_start + effective_batch_size]
            batch_outputs = _generate_batch(
                batch_items,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            for item, (raw_comp, emitted_eos_id) in zip(batch_items, batch_outputs):
                prompt = item["prompt"]
                rendered = item["rendered"]
                prompt_ids = item["prompt_ids"]
                prompt_len = len(prompt_ids)

                raw_text = tokenizer.decode(raw_comp, skip_special_tokens=False)
                clean_text = normalize_teacher_completion(prompt["domain"], raw_text)
                clean_full_ids = list(
                    tokenizer(rendered + clean_text, add_special_tokens=False)["input_ids"]
                )
                if len(clean_full_ids) <= prompt_len and raw_comp:
                    clean_full_ids = [*prompt_ids, *raw_comp]
                if emitted_eos_id is not None:
                    clean_full_ids.append(emitted_eos_id)
                clean_ids = torch.tensor([clean_full_ids], device=device, dtype=torch.long)

                # Single full-sequence prefill pass on constraint-clean sequence captures
                # BOTH 5-layer tapped hidden states AND teacher top-K soft logits.
                captured: dict[int, Any] = {}
                handles = _register_teacher_tap_hooks(
                    layers,
                    target_family=target_family,
                    target_layer_ids=target_layer_ids,
                    captured=captured,
                )
                try:
                    with torch.no_grad():
                        outputs = teacher(input_ids=clean_ids, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                taps = torch.cat(
                    [captured[tid].squeeze(0) for tid in target_layer_ids], dim=-1
                ).contiguous()
                expected_tap_width = len(target_layer_ids) * int(embed_weight.shape[1])
                if int(taps.shape[-1]) != expected_tap_width:
                    raise ContractValidationError(
                        f"captured taps width {int(taps.shape[-1])} != expected "
                        f"{expected_tap_width} ({len(target_layer_ids)} * {int(embed_weight.shape[1])})"
                    )
                seq_ids = clean_ids.squeeze(0).to(device="cpu", dtype=torch.int64).contiguous()
                sample_tensors: dict[str, Any] = {"input_ids": seq_ids, "taps": taps}

                raw_logits = (
                    outputs.logits
                    if hasattr(outputs, "logits")
                    else (outputs[0] if isinstance(outputs, (tuple, list)) and outputs else None)
                )
                if teacher_top_k > 0 and raw_logits is not None:
                    vocab_size = int(raw_logits.shape[-1])
                    k_save = min(int(teacher_top_k), vocab_size)
                    top_logits, top_ids = torch.topk(raw_logits.squeeze(0), k=k_save, dim=-1)
                    sample_tensors["teacher_top_ids"] = (
                        top_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
                    )
                    sample_tensors["teacher_top_logits"] = (
                        top_logits.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                    )

                sample_file = samples_dir / f"{prompt['id']}.safetensors"
                save_file(sample_tensors, str(sample_file), metadata={"format": "pt"})
                eff_prompt_len = min(prompt_len, int(seq_ids.shape[0]))
                completion_len = int(seq_ids.shape[0]) - eff_prompt_len
                manifest_samples.append(
                    {
                        "id": prompt["id"],
                        "domain": prompt["domain"],
                        "file": f"samples/{sample_file.name}",
                        "prompt_len": eff_prompt_len,
                        "seq_len": int(seq_ids.shape[0]),
                        "completion_len": completion_len,
                        "normalized": clean_text != raw_text,
                        "has_teacher_top_k": "teacher_top_ids" in sample_tensors,
                    }
                )
                extracted_count += 1
                if extracted_count % 10 == 0 or extracted_count == len(prompts):
                    print(
                        f"[extract] {extracted_count}/{len(prompts)} samples extracted "
                        f"(last={prompt['id']} completion={completion_len} tok, "
                        f"elapsed={time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    resolved_teacher_repo = teacher_repo or str(teacher_snapshot)
    resolved_teacher_revision = (
        teacher_revision
        if teacher_revision is not None
        else _read_snapshot_source_revision(teacher_snapshot)
    )
    manifest = {
        "target_family": target_family,
        "target_layer_ids": list(target_layer_ids),
        "teacher_snapshot": str(teacher_snapshot),
        "teacher_repo": resolved_teacher_repo,
        "teacher_revision": resolved_teacher_revision,
        "teacher_license": teacher_license,
        "extract_batch_size": effective_batch_size,
        "teacher_top_k": int(teacher_top_k),
        "disjoint": disjoint_report,
        "target_io": "target_io.safetensors",
        "samples": manifest_samples,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# Phase 2: DFlash2 LoRA Distillation (or From-Scratch Training) & Export
# ---------------------------------------------------------------------------


def _sample_block_windows(
    prompt_len: int,
    seq_len: int,
    block_size: int,
    *,
    stride: int,
    max_windows_per_sample: int,
) -> list[int]:
    """Anchor indices ``c`` in ``[prompt_len - 1, seq_len - block_size]``."""
    start = max(1, prompt_len - 1)
    end = seq_len - block_size
    if end < start:
        return []
    anchors = list(range(start, end + 1, max(1, stride)))
    if len(anchors) > max_windows_per_sample:
        step = len(anchors) / max_windows_per_sample
        anchors = [anchors[int(i * step)] for i in range(max_windows_per_sample)]
    return anchors


def count_split_block_windows(
    samples: Sequence[Mapping[str, Any]],
    *,
    block_size: int,
    stride: int,
    max_windows_per_sample: int,
) -> int:
    """Count total usable DFlash2 training/validation windows across ``samples``."""
    total = 0
    for rec in samples:
        total += len(
            _sample_block_windows(
                int(rec["prompt_len"]),
                int(rec["seq_len"]),
                block_size,
                stride=stride,
                max_windows_per_sample=max_windows_per_sample,
            )
        )
    return total


def require_nonempty_validation_windows(
    val_samples: Sequence[Mapping[str, Any]],
    *,
    block_size: int,
    stride: int,
    max_windows_per_sample: int,
) -> int:
    """Fail closed if held-out validation samples yield zero usable DFlash2 block windows."""
    count = count_split_block_windows(
        val_samples,
        block_size=block_size,
        stride=stride,
        max_windows_per_sample=max_windows_per_sample,
    )
    if count == 0:
        raise DistillError(
            "validation split produced 0 usable block windows "
            f"(block_size={block_size}, val_samples={len(val_samples)}); "
            "cannot select best-val checkpoint without non-empty validation coverage"
        )
    return count


def stratified_train_val_split(
    samples: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic disjoint per-domain train/val split taking ``max(1, len(dom) // 8)`` val per domain.

    Never duplicates a training sample into ``val_samples``: when every domain has only a single
    sample but at least 2 total samples exist, holds out the last sample strictly for validation;
    raises ``DistillError`` when fewer than 2 samples exist overall.
    """
    if len(samples) < 2:
        raise DistillError(
            f"cannot form a disjoint train/val split from {len(samples)} sample(s); need at least 2"
        )
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for rec in samples:
        dom = str(rec.get("domain") or "default")
        by_domain.setdefault(dom, []).append(dict(rec))

    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    for dom_samples in by_domain.values():
        if len(dom_samples) >= 2:
            val_per_domain = max(1, len(dom_samples) // 8)
            train_samples.extend(dom_samples[:-val_per_domain])
            val_samples.extend(dom_samples[-val_per_domain:])
        else:
            train_samples.extend(dom_samples)
    if not val_samples:
        val_samples.append(train_samples.pop())
    if not train_samples or not val_samples:
        raise DistillError("stratified train/val split produced an empty partition")
    return train_samples, val_samples


def warmup_cosine_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_fraction: float = 0.1,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup over first ``warmup_fraction`` of steps, then cosine decay to ``min_lr_ratio``."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))
    if warmup_steps >= total_steps:
        warmup_steps = max(1, total_steps - 1)
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def is_better_val_metrics(
    candidate: Mapping[str, float],
    best: Mapping[str, float],
    *,
    tie_eps: float = 1e-4,
) -> bool:
    """Return True if ``candidate`` beats ``best`` on accepted_prefix (tie-break: lower distill_loss)."""
    cand_acc = float(candidate.get("accepted_prefix", 0.0))
    best_acc = float(best.get("accepted_prefix", 0.0))
    if cand_acc > best_acc + tie_eps:
        return True
    if abs(cand_acc - best_acc) <= tie_eps:
        cand_loss = float(candidate.get("distill_loss", candidate.get("ce_loss", float("inf"))))
        best_loss = float(best.get("distill_loss", best.get("ce_loss", float("inf"))))
        return cand_loss < best_loss
    return False


def compute_soft_kl_loss(
    draft_logits: Any,
    teacher_top_ids: Any,
    teacher_top_logits: Any,
    pos_w: Any,
    *,
    kl_temperature: float = 1.0,
) -> Any:
    """Weighted top-K soft-logit KL divergence between teacher and draft distributions.

    For anchor ``c``, ``draft_logits`` predicts ``seq_ids[c + 1 .. c + B - 1]`` and MUST be
    aligned against teacher prefill logits at ``teacher_top_{ids,logits}[c : c + B - 1]``.
    """
    torch, _, F = _require_torch()
    if kl_temperature <= 0.0:
        raise ValueError(f"kl_temperature must be > 0, got {kl_temperature}")
    logits_2d = draft_logits.squeeze(0) if draft_logits.ndim == 3 else draft_logits
    t_logits = teacher_top_logits.to(device=logits_2d.device, dtype=torch.float32)
    t_ids = teacher_top_ids.to(device=logits_2d.device, dtype=torch.long)
    p_teacher = F.softmax(t_logits / kl_temperature, dim=-1)  # [B-1, K]
    log_p_draft = F.log_softmax(logits_2d.float() / kl_temperature, dim=-1)  # [B-1, V]
    gathered_log_p = log_p_draft.gather(-1, t_ids)  # [B-1, K]
    per_pos_kl = (
        p_teacher * (torch.log(p_teacher.clamp_min(1e-12)) - gathered_log_p)
    ).sum(dim=-1) * (kl_temperature**2)  # [B-1]
    return (per_pos_kl * pos_w.to(device=logits_2d.device, dtype=torch.float32)).sum()


def train_dflash2_distill(
    dataset_dir: Path,
    output_checkpoint_dir: Path,
    *,
    target_family: str = "qwen35",
    init_from_draft: Path | None = None,
    from_scratch: bool = False,
    from_scratch_config: Mapping[str, Any] | None = None,
    target_spec: Mapping[str, Any] | None = None,
    draft_license: str = "Apache-2.0",
    teacher_repo: str | None = None,
    teacher_revision: str | None = None,
    base_draft_repo: str | None = None,
    base_draft_revision: str | None = None,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    lora_targets: Sequence[str] = DEFAULT_LORA_TARGET_SUFFIXES,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 6e-5,
    weight_decay: float = 0.05,
    kl_weight: float = 0.85,
    kl_temperature: float = 1.0,
    pos_decay: float = 0.85,
    selector_loss_weight: float = 0.25,
    window_stride: int = 3,
    max_windows_per_sample: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Train DFlash2 via LoRA (``--init-from-draft``) or full params (``--from-scratch``)."""
    if bool(init_from_draft) == bool(from_scratch):
        raise DistillError("specify exactly one of `init_from_draft` or `from_scratch=True`")
    if not (0.0 <= kl_weight <= 1.0):
        raise DistillError(f"`kl_weight` must be in [0, 1], got {kl_weight}")
    if kl_temperature <= 0.0:
        raise DistillError(f"`kl_temperature` must be > 0, got {kl_temperature}")
    if init_from_draft is not None:
        validate_source_license(init_from_draft, draft_license, role="base draft")

    cls = build_torch_dflash2_classes()
    torch = cls["torch"]
    F = cls["F"]
    from safetensors.torch import load_file

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    resolved_teacher_repo = (
        teacher_repo
        or manifest.get("teacher_repo")
        or manifest.get("teacher_snapshot")
        or "unknown"
    )
    resolved_teacher_revision = (
        teacher_revision if teacher_revision is not None else manifest.get("teacher_revision")
    )
    if init_from_draft is not None:
        resolved_base_draft_repo: str | None = base_draft_repo or str(init_from_draft)
        resolved_base_draft_revision: str | None = (
            base_draft_revision
            if base_draft_revision is not None
            else _read_snapshot_source_revision(Path(init_from_draft))
        )
    else:
        resolved_base_draft_repo = None
        resolved_base_draft_revision = None

    target_io = load_file(str(dataset_dir / manifest["target_io"]))

    if init_from_draft is not None:
        raw_cfg = json.loads((Path(init_from_draft) / "config.json").read_text(encoding="utf-8"))
        cfg = parse_dflash2_config(raw_cfg)
        model = cls["DFlash2DraftModel"](cfg).to(device=device, dtype=torch.bfloat16)
        shards = sorted(Path(init_from_draft).glob("*.safetensors"))
        loaded: dict[str, Any] = {}
        for shard in shards:
            loaded.update(load_file(str(shard)))
        model.load_strict_state_dict(loaded)
        lora_modules = cls["inject_lora"](
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_suffixes=lora_targets,
        )
        mode_name = "lora"
        io_dtype = torch.bfloat16
        use_cuda_bf16_autocast = False
    else:
        if from_scratch_config is not None:
            raw_cfg = dict(from_scratch_config)
        else:
            raw_cfg = (
                dict(QWEN4_35B_DFLASH2_CONFIG)
                if target_family == "qwen4"
                else dict(QWEN38_27B_DFLASH2_CONFIG)
            )
        cfg = parse_dflash2_config(raw_cfg)
        # Keep from-scratch master weights in FP32 so AdamW updates never underflow in BF16;
        # run forward under CUDA BF16 autocast and cast exported tensors to BF16 on export only.
        model = cls["DFlash2DraftModel"](cfg).to(device=device, dtype=torch.float32)
        # Standard small normal initialization matching initializer_range=0.02.
        for name, param in model.named_parameters():
            if "norm" in name:
                torch.nn.init.ones_(param)
            elif "base_kernel" in name:
                torch.nn.init.zeros_(param)
                param.data[:, 0, :] = 1.0
            else:
                torch.nn.init.normal_(param, mean=0.0, std=0.02)
        lora_modules = []
        mode_name = "from-scratch"
        use_cuda_bf16_autocast = device.type == "cuda"
        io_dtype = torch.bfloat16 if use_cuda_bf16_autocast else torch.float32

    embed_weight = target_io["embed_tokens.weight"].to(device=device, dtype=io_dtype)
    lm_head_weight = target_io["lm_head.weight"].to(device=device, dtype=io_dtype)
    validate_dataset_target_layer_ids(manifest, cfg)

    # Stratified per-domain train/val split so both describer_json and h3_expand are evaluated.
    samples = list(manifest["samples"])
    train_samples, val_samples = stratified_train_val_split(samples)

    pos_w = torch.tensor(
        position_loss_weights(cfg.block_size - 1, pos_decay),
        device=device,
        dtype=torch.float32,
    )
    max_ctx = cfg.context_rows or 2047
    ce_weight = 1.0 - kl_weight

    def _compute_window_loss(
        seq_ids: Any,
        taps: Any,
        anchor_c: int,
        *,
        teacher_top_ids: Any = None,
        teacher_top_logits: Any = None,
    ) -> tuple[Any, dict[str, float]]:
        ctx_start = max(0, anchor_c - max_ctx)
        ctx_taps = taps[ctx_start:anchor_c].unsqueeze(0).to(device=device, dtype=io_dtype)
        ctx_pos = torch.arange(ctx_start, anchor_c, device=device, dtype=torch.long)
        blk_pos = torch.arange(anchor_c, anchor_c + cfg.block_size, device=device, dtype=torch.long)

        anchor_tok = int(seq_ids[anchor_c].item())
        blk_ids = torch.full(
            (1, cfg.block_size), cfg.mask_token_id, device=device, dtype=torch.long
        )
        blk_ids[0, 0] = anchor_tok
        blk_embeds = F.embedding(blk_ids, embed_weight)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_cuda_bf16_autocast
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            draft_rows = model.forward_block(
                ctx_taps, blk_embeds, ctx_positions=ctx_pos, blk_positions=blk_pos
            )  # [1, B-1, H]
            raw_logits = F.linear(draft_rows, lm_head_weight)  # [1, B-1, V]
        logits = model.transform_logits(raw_logits)
        targets = seq_ids[anchor_c + 1 : anchor_c + cfg.block_size].to(device=device, dtype=torch.long)

        per_pos_ce = F.cross_entropy(logits.squeeze(0), targets, reduction="none")  # [B-1]
        ce_loss = (per_pos_ce * pos_w).sum()

        kl_loss_val = 0.0
        if (
            teacher_top_ids is not None
            and teacher_top_logits is not None
            and kl_weight > 0.0
        ):
            # Draft row j predicts seq_ids[c + 1 + j], which corresponds to teacher prefill
            # logit index c + j (slice [c : c + B - 1]).
            t_ids_win = teacher_top_ids[anchor_c : anchor_c + cfg.block_size - 1]
            t_logits_win = teacher_top_logits[anchor_c : anchor_c + cfg.block_size - 1]
            kl_loss = compute_soft_kl_loss(
                logits,
                t_ids_win,
                t_logits_win,
                pos_w,
                kl_temperature=kl_temperature,
            )
            distill_loss = kl_weight * kl_loss + ce_weight * ce_loss
            kl_loss_val = float(kl_loss.detach().item())
        else:
            distill_loss = ce_loss

        total_loss = distill_loss
        sel_loss_val = 0.0
        if selector_loss_weight > 0.0:
            k_cand = min(cfg.selector_top_k, logits.shape[-1])
            top_vals, top_ids = torch.topk(logits, k=k_cand, dim=-1)  # [1, B-1, K]
            # Ensure ground-truth target token is inside the top-K candidates so selector CE is well-defined.
            in_top = (top_ids.squeeze(0) == targets.unsqueeze(-1)).any(dim=-1)  # [B-1]
            cand_ids = top_ids.clone()
            cand_unary = top_vals.clone()
            for pos_i in range(cfg.block_size - 1):
                if not bool(in_top[pos_i]):
                    gold = int(targets[pos_i].item())
                    cand_ids[0, pos_i, -1] = gold
                    cand_unary[0, pos_i, -1] = logits[0, pos_i, gold]
            gold_idx = (cand_ids.squeeze(0) == targets.unsqueeze(-1)).float().argmax(dim=-1)
            pred_ids = seq_ids[anchor_c : anchor_c + cfg.block_size - 1].unsqueeze(0).to(
                device=device, dtype=torch.long
            )
            with autocast_ctx:
                sel_scores = model.candidate_selector.score_gold_predecessors(
                    cand_ids, cand_unary, draft_rows, pred_ids
                )  # [1, B-1, K]
            sel_per_pos = F.cross_entropy(sel_scores.squeeze(0), gold_idx, reduction="none")
            sel_loss = (sel_per_pos * pos_w).sum()
            total_loss = distill_loss + selector_loss_weight * sel_loss
            sel_loss_val = float(sel_loss.detach().item())

        # Greedy prefix acceptance length estimate (matches target tokens contiguously from pos 0).
        preds = logits.squeeze(0).argmax(dim=-1)
        matches = (preds == targets).tolist()
        accepted_prefix = 0
        for ok in matches:
            if ok:
                accepted_prefix += 1
            else:
                break
        return total_loss, {
            "distill_loss": float(distill_loss.detach().item()),
            "kl_loss": kl_loss_val,
            "ce_loss": float(ce_loss.detach().item()),
            "selector_loss": sel_loss_val,
            "pos0_acc": float(matches[0]) if matches else 0.0,
            "accepted_prefix": float(accepted_prefix),
        }

    metric_keys = (
        "distill_loss",
        "kl_loss",
        "ce_loss",
        "selector_loss",
        "pos0_acc",
        "accepted_prefix",
    )

    @torch.no_grad()
    def _evaluate_with_domains(
        sample_records: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        model.eval()
        totals = {k: 0.0 for k in metric_keys}
        count = 0
        dom_totals: dict[str, dict[str, float]] = {}
        dom_counts: dict[str, int] = {}
        for rec in sample_records:
            dom = str(rec.get("domain") or "default")
            if dom not in dom_totals:
                dom_totals[dom] = {k: 0.0 for k in metric_keys}
                dom_counts[dom] = 0
            blob = load_file(str(dataset_dir / rec["file"]))
            seq_ids = blob["input_ids"]
            taps = blob["taps"]
            t_top_ids = blob.get("teacher_top_ids")
            t_top_logits = blob.get("teacher_top_logits")
            anchors = _sample_block_windows(
                rec["prompt_len"],
                rec["seq_len"],
                cfg.block_size,
                stride=window_stride,
                max_windows_per_sample=max_windows_per_sample,
            )
            for c in anchors:
                _, m = _compute_window_loss(
                    seq_ids,
                    taps,
                    c,
                    teacher_top_ids=t_top_ids,
                    teacher_top_logits=t_top_logits,
                )
                for k in metric_keys:
                    totals[k] += m[k]
                    dom_totals[dom][k] += m[k]
                count += 1
                dom_counts[dom] += 1
        if count == 0:
            raise DistillError(
                "validation split produced 0 usable block windows "
                f"(block_size={cfg.block_size}, val_samples={len(eval_samples)}); "
                "cannot select best-val checkpoint without non-empty validation coverage"
            )
        combined = {k: (v / count) for k, v in totals.items()}
        per_domain = {
            dom: {k: (v / dom_counts[dom] if dom_counts[dom] else 0.0) for k, v in d_tot.items()}
            for dom, d_tot in dom_totals.items()
        }
        return combined, per_domain

    def _snapshot_trainable() -> dict[str, Any]:
        return {
            name: param.detach().to(device="cpu").clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _restore_trainable(snapshot: Mapping[str, Any]) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snapshot:
                    param.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))

    require_nonempty_validation_windows(
        val_samples,
        block_size=cfg.block_size,
        stride=window_stride,
        max_windows_per_sample=max_windows_per_sample,
    )
    baseline_val, baseline_per_domain_val = _evaluate_with_domains(val_samples)
    print(
        f"[train] baseline validation metrics: {json.dumps(baseline_val)} "
        f"per_domain={json.dumps(baseline_per_domain_val)}",
        flush=True,
    )

    # Snapshot epoch-0 trainable parameters before training so we always export best-val weights.
    best_epoch = 0
    best_val = dict(baseline_val)
    best_per_domain_val = {dom: dict(vals) for dom, vals in baseline_per_domain_val.items()}
    best_state = _snapshot_trainable()

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_dtypes = sorted({str(p.dtype).replace("torch.", "") for p in trainable})
    trainable_params = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)

    # Pre-index training windows so warmup + cosine LR schedule knows exact optimizer step count.
    all_windows: list[tuple[dict[str, Any], int]] = []
    for rec in train_samples:
        anchors = _sample_block_windows(
            rec["prompt_len"],
            rec["seq_len"],
            cfg.block_size,
            stride=window_stride,
            max_windows_per_sample=max_windows_per_sample,
        )
        for c in anchors:
            all_windows.append((rec, c))
    if not all_windows:
        raise DistillError("no valid training windows found in extracted dataset")

    accum_denom = max(1, batch_size * grad_accum)
    steps_per_epoch = max(1, math.ceil(len(all_windows) / accum_denom))
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine_lr_multiplier(
            step, total_steps, warmup_fraction=0.1, min_lr_ratio=0.1
        ),
    )

    history: list[dict[str, Any]] = []
    t_start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_windows = 0
        micro_accum = 0

        # Group by sample so we read each safetensors file once per epoch.
        sample_order = list(train_samples)
        perm = torch.randperm(len(sample_order)).tolist()
        for s_idx in perm:
            rec = sample_order[s_idx]
            blob = load_file(str(dataset_dir / rec["file"]))
            seq_ids = blob["input_ids"]
            taps = blob["taps"]
            t_top_ids = blob.get("teacher_top_ids")
            t_top_logits = blob.get("teacher_top_logits")
            anchors = _sample_block_windows(
                rec["prompt_len"],
                rec["seq_len"],
                cfg.block_size,
                stride=window_stride,
                max_windows_per_sample=max_windows_per_sample,
            )
            for c in anchors:
                loss, _ = _compute_window_loss(
                    seq_ids,
                    taps,
                    c,
                    teacher_top_ids=t_top_ids,
                    teacher_top_logits=t_top_logits,
                )
                (loss / accum_denom).backward()
                epoch_loss += float(loss.detach().item())
                epoch_windows += 1
                micro_accum += 1
                if micro_accum >= accum_denom:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    micro_accum = 0

        if micro_accum > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        val_metrics, val_per_domain = _evaluate_with_domains(val_samples)
        improved = is_better_val_metrics(val_metrics, best_val)
        if improved:
            best_epoch = epoch
            best_val = dict(val_metrics)
            best_per_domain_val = {dom: dict(vals) for dom, vals in val_per_domain.items()}
            best_state = _snapshot_trainable()
        ep_record = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(1, epoch_windows),
            "val": val_metrics,
            "per_domain_val": val_per_domain,
            "is_best": improved,
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        history.append(ep_record)
        print(f"[train] epoch {epoch}/{epochs}: {json.dumps(ep_record)}", flush=True)

    # Restore best-val trainable parameters before merging LoRA & exporting.
    _restore_trainable(best_state)
    print(
        f"[train] restored best-val weights from epoch {best_epoch}: {json.dumps(best_val)}",
        flush=True,
    )

    merged_layers = 0
    if mode_name == "lora":
        merged_layers = cls["merge_lora_weights"](model, dtype=torch.bfloat16)

    training_summary = {
        "mode": mode_name,
        "target_family": target_family,
        "teacher_repo": resolved_teacher_repo,
        "teacher_revision": resolved_teacher_revision,
        "base_draft_repo": resolved_base_draft_repo,
        "base_draft_revision": resolved_base_draft_revision,
        "lora_rank": lora_rank if mode_name == "lora" else None,
        "lora_alpha": lora_alpha if mode_name == "lora" else None,
        "lora_dropout": lora_dropout if mode_name == "lora" else None,
        "lora_modules_wrapped": len(lora_modules),
        "lora_modules_merged": merged_layers,
        "trainable_parameters": trainable_params,
        "trainable_dtypes": trainable_dtypes,
        "autocast_bf16": use_cuda_bf16_autocast,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "kl_weight": kl_weight,
        "ce_weight": ce_weight,
        "kl_temperature": kl_temperature,
        "pos_decay": pos_decay,
        "selector_loss_weight": selector_loss_weight,
        "window_stride": window_stride,
        "max_windows_per_sample": max_windows_per_sample,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_epoch": best_epoch,
        "baseline_val": baseline_val,
        "baseline_per_domain_val": baseline_per_domain_val,
        "best_val": best_val,
        "per_domain_val": best_per_domain_val,
        "final_val": history[-1]["val"] if history else baseline_val,
        "history": history,
    }

    validation = export_dflash2_checkpoint(
        model,
        raw_cfg,
        output_checkpoint_dir,
        target_family=target_family,
        target_spec=target_spec,
        teacher_repo=resolved_teacher_repo,
        teacher_revision=resolved_teacher_revision,
        base_draft_repo=resolved_base_draft_repo,
        base_draft_revision=resolved_base_draft_revision,
        training_summary=training_summary,
    )
    return {"training": training_summary, "validation": validation}


# ---------------------------------------------------------------------------
# Public Hub Publication (Reusing scripts/ci/publish_hf_tiers.py patterns)
# ---------------------------------------------------------------------------


def _validate_publish_repo(repo_id: str) -> str:
    """Ensure ``publish_repo`` matches ``^SceneWorks/[A-Za-z0-9._-]+$`` without traversal."""
    if (
        not isinstance(repo_id, str)
        or not PUBLISH_REPO_RE.fullmatch(repo_id)
        or ".." in repo_id
        or repo_id.split("/", 1)[1] in (".", "..")
    ):
        raise DistillError(
            f"publish_repo must match ^SceneWorks/[A-Za-z0-9._-]+$ with no '..' traversal, got {repo_id!r}"
        )
    return repo_id


def publish_dflash2_checkpoint(
    checkpoint_dir: Path,
    repo_id: str,
    commit_message: str,
    *,
    target_family: str = "qwen35",
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Publish a validated Apache-2.0 DFlash2 checkpoint publicly under ``SceneWorks/``."""
    _validate_publish_repo(repo_id)
    validate_source_license(repo_id, "Apache-2.0", role="publish target")
    validation = validate_exported_checkpoint(
        checkpoint_dir, target_family=target_family, require_license=True
    )

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from huggingface_hub.errors import FileDuplicationError, HfHubHTTPError
    from scripts.ci.publish_hf_tiers import (
        ATTEMPTS,
        EXCLUDED_TOP_LEVEL,
        file_digests,
        lfs_sha256,
        matches,
        repository_head,
    )

    local: dict[str, Path] = {}
    for path in sorted(Path(checkpoint_dir).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(checkpoint_dir)
        if rel.parts[0] in EXCLUDED_TOP_LEVEL:
            continue
        if ".cache" in rel.parts or any(part.startswith(".") for part in rel.parts):
            continue
        local[rel.as_posix()] = path
    required_files = ("config.json", "model.safetensors", "LICENSE", "SOURCE_REVISION.json")
    missing_files = [name for name in required_files if name not in local]
    if missing_files:
        raise ContractValidationError(
            f"checkpoint {checkpoint_dir} is missing required publication files: {', '.join(missing_files)}"
        )

    api = HfApi()
    identity = api.whoami()
    if not identity.get("name"):
        raise DistillError("an authenticated Hugging Face identity is required for publication")
    print(f"[publish] publishing {repo_id} as {identity['name']}", flush=True)

    digests = {rpath: file_digests(lpath) for rpath, lpath in local.items()}
    for rpath, (size, sha, _) in sorted(digests.items()):
        print(f"[publish] local {rpath} {size} B sha256 {sha}", flush=True)

    refusals = (FileDuplicationError, HfHubHTTPError, ValueError)
    revision = ""
    for attempt in range(1, ATTEMPTS + 1):
        base = repository_head(api, repo_id)
        remote = {s.rfilename: s for s in base.siblings or []}
        deletions = [
            CommitOperationDelete(path_in_repo=path)
            for path in sorted(remote.keys() - local.keys())
            if not path.startswith(".")
        ]
        absent = [path for path in sorted(local) if not matches(remote.get(path), *digests[path])]
        if not deletions and not absent:
            revision = base.sha
            print(f"[publish] {repo_id} already holds identical files at {revision}", flush=True)
            break
        operations = [
            *deletions,
            *(
                CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(local[path]))
                for path in absent
            ),
        ]
        try:
            revision = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=operations,
                commit_message=commit_message,
                parent_commit=base.sha,
            ).oid
            break
        except refusals as error:
            if api.model_info(repo_id).sha == base.sha or attempt == ATTEMPTS:
                raise
            print(f"[publish] {repo_id} changed during commit; retrying ({attempt}/{ATTEMPTS})", flush=True)

    published = api.model_info(repo_id, revision=revision, files_metadata=True)
    siblings = {s.rfilename: s for s in published.siblings or []}
    failures = [
        path for path in sorted(local) if not matches(siblings.get(path), *digests[path])
    ]
    if failures:
        raise DistillError(f"{repo_id}@{revision} failed post-upload verification: {failures}")

    report = {
        "repository": repo_id,
        "revision": revision,
        "private": bool(getattr(published, "private", False)),
        "publishedBy": identity["name"],
        "validation": validation,
        "files": [
            {
                "path": path,
                "size": digests[path][0],
                "sha256": digests[path][1],
                "remoteCheck": "lfs-sha256" if lfs_sha256(siblings[path]) else "git-blob-sha1",
            }
            for path in sorted(local)
        ],
    }
    if report_path is not None:
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Workflow Request Planner & Runner (for real-weights-dflash2-distill.yml)
# ---------------------------------------------------------------------------


def _parse_bounded_int(
    req: Mapping[str, Any],
    key: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    raw = req.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise DistillError(f"`{key}` must be an integer, got {raw!r}")
    if min_value is not None and raw < min_value:
        raise DistillError(f"`{key}` must be >= {min_value}, got {raw}")
    if max_value is not None and raw > max_value:
        raise DistillError(f"`{key}` must be <= {max_value}, got {raw}")
    return raw


def _parse_bounded_float(
    req: Mapping[str, Any],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    raw = req.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise DistillError(f"`{key}` must be a finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise DistillError(f"`{key}` must be finite, got {raw!r}")
    if min_value is not None:
        if (val < min_value) if min_inclusive else (val <= min_value):
            op = ">=" if min_inclusive else ">"
            raise DistillError(f"`{key}` must be {op} {min_value}, got {val}")
    if max_value is not None:
        if (val > max_value) if max_inclusive else (val >= max_value):
            op = "<=" if max_inclusive else "<"
            raise DistillError(f"`{key}` must be {op} {max_value}, got {val}")
    return val


def _validate_local_source_path(raw_value: str, *, role: str) -> str:
    """Require an absolute, normalized local filesystem path without URL schemes or traversal."""
    if not raw_value or raw_value != raw_value.strip():
        raise DistillError(f"local {role} path must be non-empty without surrounding whitespace: {raw_value!r}")
    if any(ch in raw_value for ch in ("\x00", "\n", "\r")):
        raise DistillError(f"local {role} path contains forbidden control characters: {raw_value!r}")
    if URL_SCHEME_RE.match(raw_value):
        raise DistillError(
            f"URL schemes are forbidden in {role} source spec: {raw_value!r}; "
            "use a pinned `hub:<org>/<repo>@<40-hex>` spec or an absolute local path"
        )
    if WINDOWS_ABS_PATH_RE.match(raw_value):
        remainder = raw_value[2:]
        segments = [seg for seg in re.split(r"[\\/]+", remainder) if seg]
    elif raw_value.startswith("/") and not raw_value.startswith("//"):
        if "\\" in raw_value:
            raise DistillError(f"backslashes are forbidden in POSIX {role} path: {raw_value!r}")
        segments = [seg for seg in raw_value.split("/") if seg]
    else:
        raise DistillError(
            f"local {role} path must be an absolute local path, got {raw_value!r}"
        )
    if any(seg in (".", "..") for seg in segments):
        raise DistillError(
            f"local {role} path must be normalized with no '.' or '..' segments: {raw_value!r}"
        )
    return raw_value


def _resolve_source_spec(
    raw_value: str,
    *,
    role: str,
    declared_license: str,
) -> dict[str, Any]:
    if not isinstance(raw_value, str) or not raw_value or raw_value != raw_value.strip():
        raise DistillError(f"{role} source spec must be a non-empty string, got {raw_value!r}")
    if raw_value in NAMED_PINS:
        repo, rev, subfolder, pin_lic = NAMED_PINS[raw_value]
        validate_source_license(f"{repo}@{rev}", pin_lic, role=role)
        return {
            "kind": "hub",
            "repository": repo,
            "revision": rev,
            "subfolder": subfolder,
            "license": pin_lic,
        }
    if raw_value.startswith("hub:"):
        hub_match = HUB_PIN_RE.match(raw_value)
        if not hub_match:
            raise DistillError(
                f"malformed hub: spec for {role}: {raw_value!r}; "
                "expected 'hub:<org>/<repo>@<40-hex>[/<subpath>]'"
            )
        repo = hub_match.group("repo")
        rev = hub_match.group("rev")
        raw_subpath = hub_match.group("subpath") or ""
        if raw_subpath:
            if "\\" in raw_subpath or ":" in raw_subpath:
                raise DistillError(
                    f"invalid hub subpath for {role}: {raw_subpath!r} "
                    "(backslashes and colons are forbidden)"
                )
            parts = raw_subpath.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise DistillError(
                    f"invalid hub subpath for {role}: {raw_subpath!r} "
                    "(empty, '.', and '..' segments are forbidden)"
                )
        validate_source_license(f"{repo}@{rev}", declared_license, role=role)
        return {
            "kind": "hub",
            "repository": repo,
            "revision": rev,
            "subfolder": raw_subpath,
            "license": declared_license,
        }
    local_path = _validate_local_source_path(raw_value, role=role)
    validate_source_license(local_path, declared_license, role=role)
    return {"kind": "local", "path": local_path, "license": declared_license}


def plan_workflow_request(
    raw_request: str | Mapping[str, Any],
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate ``DFLASH2_DISTILL_REQUEST`` JSON and emit a ``stage_pinned_hub_snapshots.py`` plan."""
    if isinstance(raw_request, str):
        text = raw_request.strip() or "{}"
        req = json.loads(text)
    else:
        req = dict(raw_request)
    if not isinstance(req, dict):
        raise DistillError("DFLASH2_DISTILL_REQUEST must be a JSON object")

    mode = str(req.get("mode", "preflight"))
    if mode not in ("preflight", "distill", "bench-only"):
        raise DistillError(f"unsupported mode {mode!r}; expected preflight, distill, or bench-only")

    target_family = str(req.get("target_family", "qwen35"))
    if target_family not in TARGET_SPECS:
        raise DistillError(
            f"unsupported target_family {target_family!r}; expected {sorted(TARGET_SPECS)}"
        )

    from_scratch = bool(req.get("from_scratch", False))
    teacher_license = str(req.get("teacher_license", "Apache-2.0"))
    draft_license = str(req.get("draft_license", "Apache-2.0"))

    teacher_raw = str(
        req.get(
            "teacher",
            "qwen38-abliterated" if target_family == "qwen35" else "qwen4-heretic-bf16",
        )
    )
    if not teacher_raw:
        raise DistillError(
            f"target_family={target_family!r} requires an explicit pinned Apache-2.0 `teacher` "
            "(e.g. `hub:aimeri/Qwen4-35B-A3B-heretic@<40-hex>`)"
        )
    teacher_spec = _resolve_source_spec(
        teacher_raw, role="teacher", declared_license=teacher_license
    )

    base_draft_spec = None
    if not from_scratch:
        default_draft = "qwen38-dflash2" if target_family == "qwen35" else "qwen4-dflash2"
        draft_raw = req.get("init_from_draft", default_draft)
        if not draft_raw:
            raise DistillError("`init_from_draft` is required unless `from_scratch` is true")
        base_draft_spec = _resolve_source_spec(
            str(draft_raw), role="base draft", declared_license=draft_license
        )

    distilled_spec = None
    if mode == "bench-only":
        distilled_raw = req.get("distilled_draft")
        if not distilled_raw:
            raise DistillError("mode='bench-only' requires `distilled_draft`")
        distilled_spec = _resolve_source_spec(
            str(distilled_raw), role="distilled draft", declared_license="Apache-2.0"
        )

    domains = list(req.get("domains", ["describer_json", "h3_expand"]))
    max_prompts = _parse_bounded_int(
        req,
        "max_prompts_per_domain",
        64,
        min_value=1,
        max_value=min(len(DESCRIBER_TRAINING_SCENES), len(H3_EXPAND_TRAINING_IDEAS)),
    )
    max_new_tokens_extract = _parse_bounded_int(req, "max_new_tokens_extract", 320, min_value=1)
    extract_batch_size = _parse_bounded_int(req, "extract_batch_size", 8, min_value=1)
    teacher_top_k = _parse_bounded_int(req, "teacher_top_k", 64, min_value=0)
    window_stride = _parse_bounded_int(req, "window_stride", 3, min_value=1)
    max_windows_per_sample = _parse_bounded_int(req, "max_windows_per_sample", 64, min_value=1)
    lora_rank = _parse_bounded_int(req, "lora_rank", 16, min_value=1)
    lora_alpha = _parse_bounded_float(req, "lora_alpha", 32.0, min_value=0.0, min_inclusive=False)
    lora_dropout = _parse_bounded_float(
        req, "lora_dropout", 0.05, min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=False
    )
    epochs = _parse_bounded_int(req, "epochs", 3, min_value=1)
    batch_size = _parse_bounded_int(req, "batch_size", 4, min_value=1)
    grad_accum = _parse_bounded_int(req, "grad_accum", 4, min_value=1)
    learning_rate = _parse_bounded_float(
        req, "learning_rate", 6e-5, min_value=0.0, min_inclusive=False
    )
    weight_decay = _parse_bounded_float(
        req, "weight_decay", 0.05, min_value=0.0, min_inclusive=True
    )
    kl_weight = _parse_bounded_float(
        req, "kl_weight", 0.85, min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=True
    )
    kl_temperature = _parse_bounded_float(
        req, "kl_temperature", 1.0, min_value=0.0, min_inclusive=False
    )
    pos_decay = _parse_bounded_float(
        req, "pos_decay", 0.85, min_value=0.0, min_inclusive=False, max_value=1.0, max_inclusive=True
    )
    selector_loss_weight = _parse_bounded_float(
        req, "selector_loss_weight", 0.25, min_value=0.0, min_inclusive=True
    )
    seed = _parse_bounded_int(req, "seed", 42)
    if "min_publish_acc_delta" in req and req["min_publish_acc_delta"] is None:
        min_publish_acc_delta: float | None = None
    else:
        min_publish_acc_delta = _parse_bounded_float(
            req, "min_publish_acc_delta", 0.25, min_value=0.0, min_inclusive=True
        )
    bench_max_new_tokens = _parse_bounded_int(req, "bench_max_new_tokens", 256, min_value=1)
    bench_repeats = _parse_bounded_int(req, "bench_repeats", 3, min_value=1)
    wait_minutes = _parse_bounded_float(req, "wait_minutes", 60.0, min_value=0.0, min_inclusive=True)

    # Validate prompt disjointness and license cleanliness up front during planning.
    prompts = build_training_prompts(domains=domains, max_prompts_per_domain=max_prompts)
    disjoint = verify_prompt_corpus_disjoint(prompts)

    publish = bool(req.get("publish", False))
    default_publish_repo = (
        "SceneWorks/qwen4-35b-a3b-dflash2-domain"
        if target_family == "qwen4"
        else "SceneWorks/qwen3.8-27b-dflash2-domain"
    )
    publish_repo = str(req.get("publish_repo", default_publish_repo))
    _validate_publish_repo(publish_repo)
    if mode == "bench-only" and base_draft_spec is None:
        raise DistillError(
            "`mode: 'bench-only'` requires a `base_draft` for paired benchmark comparison"
        )
    if publish:
        if mode != "distill":
            raise DistillError("`publish: true` is only allowed with `mode: 'distill'`")
        if from_scratch:
            raise DistillError(
                "`publish: true` requires a base draft for paired publish-gate evaluation "
                "and is not supported with `from_scratch: true`"
            )
        validate_source_license(publish_repo, "Apache-2.0", role="publish target")

    bench_precisions = list(req.get("bench_precisions", ["q8", "q4"]))
    for prec in bench_precisions:
        if prec not in ("q8", "q4"):
            raise DistillError(f"bench_precisions entries must be 'q8' or 'q4', got {prec!r}")
    bench_prompt_sets = list(req.get("bench_prompt_sets", ["describer_json", "h3_expand"]))
    for ps in bench_prompt_sets:
        base_ps = ps[:-7] if isinstance(ps, str) and ps.endswith(":greedy") else ps
        if base_ps not in ("describer_json", "h3_expand", "condense", "qwen38_production"):
            raise DistillError(f"unsupported bench_prompt_set {ps!r}")

    hub_snapshots: dict[str, dict[str, str]] = {}
    if teacher_spec["kind"] == "hub":
        hub_snapshots["DFLASH2_TEACHER_SNAPSHOT"] = {
            "repository": teacher_spec["repository"],
            "revision": teacher_spec["revision"],
            "subfolder": teacher_spec["subfolder"],
        }
    if base_draft_spec and base_draft_spec["kind"] == "hub":
        hub_snapshots["DFLASH2_BASE_DRAFT_SNAPSHOT"] = {
            "repository": base_draft_spec["repository"],
            "revision": base_draft_spec["revision"],
            "subfolder": base_draft_spec["subfolder"],
        }
    if distilled_spec and distilled_spec["kind"] == "hub":
        hub_snapshots["DFLASH2_DISTILLED_DRAFT_SNAPSHOT"] = {
            "repository": distilled_spec["repository"],
            "revision": distilled_spec["revision"],
            "subfolder": distilled_spec["subfolder"],
        }

    plan: dict[str, Any] = {
        "mode": mode,
        "target_family": target_family,
        "from_scratch": from_scratch,
        "teacher": teacher_spec,
        "base_draft": base_draft_spec,
        "distilled_draft": distilled_spec,
        "domains": domains,
        "max_prompts_per_domain": max_prompts,
        "max_new_tokens_extract": max_new_tokens_extract,
        "extract_batch_size": extract_batch_size,
        "teacher_top_k": teacher_top_k,
        "window_stride": window_stride,
        "max_windows_per_sample": max_windows_per_sample,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "kl_weight": kl_weight,
        "kl_temperature": kl_temperature,
        "pos_decay": pos_decay,
        "selector_loss_weight": selector_loss_weight,
        "seed": seed,
        "publish": publish,
        "publish_repo": publish_repo,
        "min_publish_acc_delta": min_publish_acc_delta,
        "run_bench": bool(req.get("run_bench", mode != "preflight")),
        "bench_precisions": bench_precisions,
        "bench_prompt_sets": bench_prompt_sets,
        "bench_max_new_tokens": bench_max_new_tokens,
        "bench_repeats": bench_repeats,
        "wait_minutes": wait_minutes,
        "disjoint": disjoint,
        "hub_snapshots": hub_snapshots,
    }
    if hub_snapshots:
        plan["asset_setup"] = "hub-snapshots"
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def _locked_cuda_python() -> str:
    """Resolve the hash-locked PyTorch/transformers/huggingface_hub interpreter via uv."""
    script = str(REPOSITORY / "scripts/release/qwen4_reference.py")
    subprocess.run(
        ["uv", "sync", "--locked", "--no-build", "--python", sys.executable, "--script", script],
        check=True,
    )
    python = subprocess.run(
        ["uv", "python", "find", "--script", script],
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout.strip()
    subprocess.run(
        [
            python,
            "-c",
            "import torch, transformers, safetensors, huggingface_hub; "
            "assert torch.cuda.is_available(), torch.__version__",
        ],
        check=True,
    )
    return python


def _resolve_staged_path(spec: Mapping[str, Any] | None, env_var: str) -> Path | None:
    if spec is None:
        return None
    if spec["kind"] == "local":
        return Path(spec["path"])
    val = os.environ.get(env_var)
    if not val:
        raise DistillError(f"staged Hub snapshot environment variable {env_var} is unset")
    return Path(val)


def _source_provenance(spec: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    """Return ``(repo_or_path, revision_or_none)`` from a planned source spec."""
    if spec is None:
        return None, None
    if spec.get("kind") == "hub":
        return str(spec["repository"]), str(spec["revision"])
    return str(spec["path"]), None


def validate_dataset_target_layer_ids(manifest: Mapping[str, Any], cfg: DFlash2Config) -> None:
    """Fail closed when extracted teacher tap layer IDs do not match the draft config's exact order."""
    raw_layers = manifest.get("target_layer_ids")
    if (
        not isinstance(raw_layers, list)
        or not raw_layers
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in raw_layers)
    ):
        raise DistillError("dataset_manifest.json is missing a non-empty integer list `target_layer_ids`")
    if tuple(raw_layers) != tuple(cfg.target_layer_ids):
        raise DistillError(
            f"dataset target_layer_ids {list(raw_layers)} do not match draft config "
            f"target_layer_ids {list(cfg.target_layer_ids)}"
        )


def _resolve_extraction_target_layer_ids(
    target_family: str, base_draft_path: Path | None
) -> tuple[int, ...]:
    """Derive extraction tap layer IDs from ``base_draft_path/config.json`` when present."""
    if base_draft_path is not None:
        raw_cfg = json.loads((Path(base_draft_path) / "config.json").read_text(encoding="utf-8"))
        return tuple(parse_dflash2_config(raw_cfg).target_layer_ids)
    default_cfg = (
        QWEN4_35B_DFLASH2_CONFIG if target_family == "qwen4" else QWEN38_27B_DFLASH2_CONFIG
    )
    return tuple(int(x) for x in default_cfg["dflash_config"]["target_layer_ids"])


def _parse_target_layer_ids_arg(raw: str) -> tuple[int, ...]:
    """Parse comma-separated non-negative integer tap layer IDs for CLI ``extract``."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise DistillError("`--target-layer-ids` must contain at least one integer layer index")
    out: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise DistillError(f"invalid integer in `--target-layer-ids`: {part!r}") from exc
        if val < 0:
            raise DistillError(f"`--target-layer-ids` entries must be >= 0, got {val}")
        out.append(val)
    return tuple(out)


def _build_speculative_bench_env(
    *,
    base_env: Mapping[str, str],
    teacher_path: Path,
    draft_dir: Path,
    precision: str,
    prompt_set: str,
    max_new_tokens: int,
    repeats: int,
    output_path: Path,
) -> dict[str, str]:
    """Build environment bindings for ``candle-llm``'s ``speculative_bench``."""
    from scripts.release import speculative_bench_campaign

    greedy_override = prompt_set.endswith(":greedy")
    base_prompt_set = prompt_set[:-7] if greedy_override else prompt_set
    clean_base = {
        name: value
        for name, value in base_env.items()
        if not name.startswith("SPECULATIVE_BENCH_")
        and name not in speculative_bench_campaign.SWITCHES
    }
    bench_env = {
        **clean_base,
        "SPECULATIVE_BENCH_SNAPSHOT": str(teacher_path),
        "SPECULATIVE_BENCH_DRAFT": str(draft_dir),
        "SPECULATIVE_BENCH_DRAFT_QUANTIZE": precision,
        "SPECULATIVE_BENCH_PROMPT_SET": base_prompt_set,
        "SPECULATIVE_BENCH_NEW_TOKENS": str(max_new_tokens),
        "SPECULATIVE_BENCH_REPEATS": str(repeats),
        "SPECULATIVE_BENCH_OPTIONS": json.dumps(
            ["off", {"proposer": "block_draft", "depth": "recommended"}]
        ),
        "SPECULATIVE_BENCH_OUTPUT": str(output_path),
    }
    if greedy_override:
        bench_env["SPECULATIVE_BENCH_SAMPLING"] = json.dumps({"temperature": 0.0})
    if base_prompt_set == "describer_json":
        bench_env["SPECULATIVE_BENCH_CONSTRAINT"] = "json"
    elif base_prompt_set == "h3_expand":
        bench_env["SPECULATIVE_BENCH_CONSTRAINT"] = "h3_expand_schema"
    return bench_env


def _query_card_free_vram_mib(device_uuid: str) -> int:
    """Query free GPU VRAM (MiB) on the claimed physical card via ``veda_cuda_guard.inventory``."""
    from scripts.release import veda_cuda_guard

    devices, _ = veda_cuda_guard.inventory(selected_uuid=device_uuid)
    if len(devices) != 1 or devices[0].get("uuid") != device_uuid:
        raise DistillError(
            f"unexpected veda_cuda_guard inventory for {device_uuid}: {devices!r}"
        )
    return int(devices[0]["free_mib"])


def _wait_for_card_free_vram(
    device_uuid: str,
    required_free_mib: int = BENCH_MIN_FREE_VRAM_MIB,
    wait_minutes: float = 60.0,
    *,
    poll_interval_s: float = 10.0,
) -> int:
    """Wait until the claimed GPU has at least ``required_free_mib`` free VRAM (prevents WDDM paging)."""
    deadline = time.monotonic() + max(0.0, float(wait_minutes)) * 60.0
    last_free_mib = 0
    while True:
        last_free_mib = _query_card_free_vram_mib(device_uuid)
        if last_free_mib >= required_free_mib:
            return last_free_mib
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise DistillError(
                f"card {device_uuid} free VRAM remained at {last_free_mib} MiB "
                f"(< {required_free_mib} MiB required) after waiting {wait_minutes} min"
            )
        print(
            f"[bench] card {device_uuid} free VRAM is {last_free_mib} MiB "
            f"(< {required_free_mib} MiB required); waiting for transient GPU process to clear...",
            flush=True,
        )
        time.sleep(min(poll_interval_s, remaining))


def evaluate_publish_gate(
    comparisons: Sequence[Mapping[str, Any]],
    *,
    min_publish_acc_delta: float | None,
) -> tuple[bool, str | None]:
    """Verify paired benchmark acceptance deltas and greedy parity before Hub publication."""
    if min_publish_acc_delta is None:
        return (
            False,
            "min_publish_acc_delta is None; refusing unchecked publication without an explicit threshold",
        )
    if not comparisons:
        return (
            False,
            "no paired speculative_bench comparisons were collected to verify min_publish_acc_delta",
        )
    failures: list[str] = []
    threshold = float(min_publish_acc_delta)
    for comp in comparisons:
        label = f"{comp.get('prompt_set', '?')}:{comp.get('precision', '?')}"
        agg = comp.get("aggregate") or {}
        if agg.get("all_greedy_identical") is False:
            failures.append(f"{label} failed greedy token parity (all_greedy_identical=False)")
            continue
        delta = agg.get("mean_accepted_delta")
        if delta is None or isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(float(delta)):
            failures.append(f"{label} missing finite mean_accepted_delta")
            continue
        if float(delta) < threshold:
            failures.append(
                f"{label} mean_accepted_delta={float(delta):+.3f} < required {threshold:+.3f}"
            )
    if failures:
        return False, "; ".join(failures)
    return True, None


def run_workflow_job(output_dir: Path, scratch_dir: Path) -> int:
    """Orchestrate preflight / distill / verify / paired-bench / gated-publish on the CUDA runner."""
    from scripts.release import speculative_bench_campaign

    output_dir = Path(output_dir)
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads((output_dir / "plan.json").read_text(encoding="utf-8"))

    teacher_path = _resolve_staged_path(plan["teacher"], "DFLASH2_TEACHER_SNAPSHOT")
    base_draft_path = _resolve_staged_path(plan["base_draft"], "DFLASH2_BASE_DRAFT_SNAPSHOT")
    distilled_path = _resolve_staged_path(
        plan["distilled_draft"], "DFLASH2_DISTILLED_DRAFT_SNAPSHOT"
    )

    cuda_python = _locked_cuda_python()
    mode = plan["mode"]
    summary: dict[str, Any] = {
        "mode": mode,
        "target_family": plan["target_family"],
        "teacher": str(teacher_path),
        "base_draft": str(base_draft_path) if base_draft_path else None,
        "disjoint": plan["disjoint"],
    }

    if mode == "preflight":
        if base_draft_path is not None:
            summary["base_draft_validation"] = validate_exported_checkpoint(
                base_draft_path, target_family=plan["target_family"], require_license=False
            )
        summary["cuda_python"] = cuda_python
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    required_vram = 62 * GIB if plan["target_family"] == "qwen35" else 76 * GIB
    device, lock, baseline = speculative_bench_campaign.claim_card(
        output_dir, required_vram, float(plan["wait_minutes"])
    )
    exit_code = 0
    try:
        card_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device["uuid"])}
        summary["card"] = {
            "device": device,
            "baseline": baseline,
            "required_bytes": required_vram,
        }

        exported_dir: Path | None = None
        if mode == "distill":
            dataset_dir = scratch_dir / "dataset"
            exported_dir = scratch_dir / "exported-dflash2"
            teacher_repo, teacher_revision = _source_provenance(plan["teacher"])
            base_draft_repo, base_draft_revision = _source_provenance(plan["base_draft"])
            extract_layer_ids = _resolve_extraction_target_layer_ids(
                plan["target_family"], base_draft_path
            )
            extract_cmd = [
                cuda_python,
                str(Path(__file__).resolve()),
                "extract",
                "--teacher",
                str(teacher_path),
                "--output",
                str(dataset_dir),
                "--target-family",
                plan["target_family"],
                "--target-layer-ids",
                ",".join(str(x) for x in extract_layer_ids),
                "--domains",
                ",".join(plan["domains"]),
                "--max-prompts-per-domain",
                str(plan["max_prompts_per_domain"]),
                "--max-new-tokens",
                str(plan["max_new_tokens_extract"]),
                "--extract-batch-size",
                str(plan.get("extract_batch_size", 8)),
                "--teacher-top-k",
                str(plan.get("teacher_top_k", 64)),
                "--seed",
                str(plan["seed"]),
            ]
            if teacher_repo:
                extract_cmd.extend(["--teacher-repo", teacher_repo])
            if teacher_revision:
                extract_cmd.extend(["--teacher-revision", teacher_revision])
            subprocess.run(extract_cmd, check=True, env=card_env)

            train_cmd = [
                cuda_python,
                str(Path(__file__).resolve()),
                "train",
                "--dataset",
                str(dataset_dir),
                "--output",
                str(exported_dir),
                "--target-family",
                plan["target_family"],
                "--lora-rank",
                str(plan["lora_rank"]),
                "--lora-alpha",
                str(plan["lora_alpha"]),
                "--lora-dropout",
                str(plan["lora_dropout"]),
                "--epochs",
                str(plan["epochs"]),
                "--batch-size",
                str(plan["batch_size"]),
                "--grad-accum",
                str(plan["grad_accum"]),
                "--learning-rate",
                str(plan["learning_rate"]),
                "--weight-decay",
                str(plan.get("weight_decay", 0.05)),
                "--kl-weight",
                str(plan.get("kl_weight", 0.85)),
                "--kl-temperature",
                str(plan.get("kl_temperature", 1.0)),
                "--window-stride",
                str(plan.get("window_stride", 3)),
                "--max-windows-per-sample",
                str(plan.get("max_windows_per_sample", 64)),
                "--pos-decay",
                str(plan["pos_decay"]),
                "--selector-loss-weight",
                str(plan["selector_loss_weight"]),
                "--seed",
                str(plan["seed"]),
                "--summary-out",
                str(output_dir / "distill-summary.json"),
            ]
            if teacher_repo:
                train_cmd.extend(["--teacher-repo", teacher_repo])
            if teacher_revision:
                train_cmd.extend(["--teacher-revision", teacher_revision])
            if plan["from_scratch"]:
                train_cmd.append("--from-scratch")
            else:
                train_cmd.extend(["--init-from-draft", str(base_draft_path)])
                if base_draft_repo:
                    train_cmd.extend(["--base-draft-repo", base_draft_repo])
                if base_draft_revision:
                    train_cmd.extend(["--base-draft-revision", base_draft_revision])
            subprocess.run(train_cmd, check=True, env=card_env)

            # Strict Python BlockDraftConfig + Q8/Q4 contract verification.
            summary["checkpoint_validation"] = validate_exported_checkpoint(
                exported_dir, target_family=plan["target_family"], require_license=True
            )
            distilled_path = exported_dir

        # Run paired speculative_bench BEFORE publishing so regressing checkpoints are never published.
        if mode == "bench-only" and (distilled_path is None or base_draft_path is None):
            raise DistillError(
                "`mode: 'bench-only'` cannot run without both `base_draft` and `distilled_draft`"
            )
        if plan["run_bench"] and distilled_path is not None and base_draft_path is not None:
            bench_dir = output_dir / "bench"
            bench_dir.mkdir(parents=True, exist_ok=True)
            # Build speculative_bench once with CUDA enabled.
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--release",
                    "--features",
                    "cuda",
                    "-p",
                    "candle-llm",
                    "--test",
                    "speculative_bench",
                    "--no-run",
                ],
                check=True,
                cwd=str(REPOSITORY),
                env=card_env,
            )

            comparisons: list[dict[str, Any]] = []
            for prec in plan["bench_precisions"]:
                for prompt_set in plan["bench_prompt_sets"]:
                    ps_slug = prompt_set.replace(":", "-")
                    docs: dict[str, Path] = {}
                    bench_min_free_mib = max(
                        BENCH_MIN_FREE_VRAM_MIB, required_vram // (1024 * 1024)
                    )
                    for arm, draft_dir in (("base", base_draft_path), ("distilled", distilled_path)):
                        _wait_for_card_free_vram(
                            str(device["uuid"]),
                            bench_min_free_mib,
                            float(plan["wait_minutes"]),
                        )
                        doc_path = bench_dir / f"{arm}-{ps_slug}-{prec}.json"
                        bench_env = _build_speculative_bench_env(
                            base_env=card_env,
                            teacher_path=teacher_path,
                            draft_dir=draft_dir,
                            precision=prec,
                            prompt_set=prompt_set,
                            max_new_tokens=int(plan["bench_max_new_tokens"]),
                            repeats=int(plan["bench_repeats"]),
                            output_path=doc_path,
                        )
                        subprocess.run(
                            [
                                "cargo",
                                "test",
                                "--locked",
                                "--release",
                                "--features",
                                "cuda",
                                "-p",
                                "candle-llm",
                                "--test",
                                "speculative_bench",
                                "--",
                                "speculative_bench_writes_the_baseline_document",
                                "--exact",
                                "--ignored",
                                "--nocapture",
                            ],
                            check=True,
                            cwd=str(REPOSITORY),
                            env=bench_env,
                        )
                        docs[arm] = doc_path

                    comp = speculative_bench_campaign.compare_draft_documents(
                        base_path=docs["base"],
                        candidate_path=docs["distilled"],
                        base_label=f"base:{prec}",
                        candidate_label=f"distilled:{prec}",
                    )
                    comp_json = bench_dir / f"paired-{ps_slug}-{prec}.json"
                    comp_md = bench_dir / f"paired-{ps_slug}-{prec}.md"
                    comp_json.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
                    comp_md.write_text(
                        speculative_bench_campaign.format_draft_comparison_markdown(comp),
                        encoding="utf-8",
                    )
                    comparisons.append(
                        {
                            "prompt_set": prompt_set,
                            "precision": prec,
                            "report_json": str(comp_json.name),
                            "aggregate": comp["aggregate"],
                        }
                    )
            summary["paired_comparisons"] = comparisons

        if mode == "distill" and plan["publish"] and exported_dir is not None:
            gate_ok, skip_reason = evaluate_publish_gate(
                summary.get("paired_comparisons", []),
                min_publish_acc_delta=plan.get("min_publish_acc_delta"),
            )
            if gate_ok:
                commit_sha = os.environ.get("GITHUB_SHA", "local")[:12]
                pub_cmd = [
                    cuda_python,
                    str(Path(__file__).resolve()),
                    "publish",
                    "--checkpoint",
                    str(exported_dir),
                    "--repo",
                    plan["publish_repo"],
                    "--target-family",
                    plan["target_family"],
                    "--message",
                    f"Publish domain-adapted DFlash2 draft ({plan['target_family']}, {commit_sha})",
                    "--report",
                    str(output_dir / "publish-report.json"),
                ]
                subprocess.run(pub_cmd, check=True, env=card_env)
                summary["publish_report"] = json.loads(
                    (output_dir / "publish-report.json").read_text(encoding="utf-8")
                )
            else:
                summary["publish_skipped_reason"] = skip_reason
                print(
                    f"[publish] SKIPPED publication to {plan['publish_repo']}: {skip_reason}",
                    flush=True,
                )
                exit_code = 1
    finally:
        lock.close()

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return exit_code


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Validate DFLASH2_DISTILL_REQUEST JSON and emit plan.json")
    p_plan.add_argument("--request", default=None, help="JSON string (defaults to $DFLASH2_DISTILL_REQUEST)")
    p_plan.add_argument("--output", type=Path, required=True)

    p_val = sub.add_parser(
        "validate-checkpoint",
        help="Validate an exported DFlash2 checkpoint against BlockDraftConfig & Q8/Q4",
    )
    p_val.add_argument("--checkpoint", type=Path, required=True)
    p_val.add_argument("--target-family", default="qwen35", choices=sorted(TARGET_SPECS))
    p_val.add_argument("--no-require-license", action="store_true")

    p_ext = sub.add_parser("extract", help="Extract teacher completions & tapped hidden states")
    p_ext.add_argument("--teacher", type=Path, required=True)
    p_ext.add_argument("--output", type=Path, required=True)
    p_ext.add_argument("--target-family", default="qwen35", choices=sorted(TARGET_SPECS))
    p_ext.add_argument(
        "--target-layer-ids",
        default=None,
        help="Optional comma-separated teacher tap layer indices (defaults to family preset)",
    )
    p_ext.add_argument("--domains", default="describer_json,h3_expand")
    p_ext.add_argument("--max-prompts-per-domain", type=int, default=64)
    p_ext.add_argument("--max-new-tokens", type=int, default=320)
    p_ext.add_argument("--extract-batch-size", type=int, default=8)
    p_ext.add_argument("--teacher-top-k", type=int, default=64)
    p_ext.add_argument("--seed", type=int, default=42)
    p_ext.add_argument("--teacher-license", default="Apache-2.0")
    p_ext.add_argument("--teacher-repo", default=None)
    p_ext.add_argument("--teacher-revision", default=None)

    p_tr = sub.add_parser("train", help="Distill DFlash2 via LoRA or from-scratch & export BF16")
    p_tr.add_argument("--dataset", type=Path, required=True)
    p_tr.add_argument("--output", type=Path, required=True)
    p_tr.add_argument("--target-family", default="qwen35", choices=sorted(TARGET_SPECS))
    p_tr.add_argument("--init-from-draft", type=Path, default=None)
    p_tr.add_argument("--from-scratch", action="store_true")
    p_tr.add_argument("--draft-license", default="Apache-2.0")
    p_tr.add_argument("--teacher-repo", default=None)
    p_tr.add_argument("--teacher-revision", default=None)
    p_tr.add_argument("--base-draft-repo", default=None)
    p_tr.add_argument("--base-draft-revision", default=None)
    p_tr.add_argument("--lora-rank", type=int, default=16)
    p_tr.add_argument("--lora-alpha", type=float, default=32.0)
    p_tr.add_argument("--lora-dropout", type=float, default=0.05)
    p_tr.add_argument("--epochs", type=int, default=3)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--learning-rate", type=float, default=6e-5)
    p_tr.add_argument("--weight-decay", type=float, default=0.05)
    p_tr.add_argument("--kl-weight", type=float, default=0.85)
    p_tr.add_argument("--kl-temperature", type=float, default=1.0)
    p_tr.add_argument("--window-stride", type=int, default=3)
    p_tr.add_argument("--max-windows-per-sample", type=int, default=64)
    p_tr.add_argument("--pos-decay", type=float, default=0.85)
    p_tr.add_argument("--selector-loss-weight", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--summary-out", type=Path, default=None)

    p_pub = sub.add_parser("publish", help="Publish validated checkpoint publicly under SceneWorks/")
    p_pub.add_argument("--checkpoint", type=Path, required=True)
    p_pub.add_argument("--repo", required=True)
    p_pub.add_argument("--target-family", default="qwen35", choices=sorted(TARGET_SPECS))
    p_pub.add_argument("--message", required=True)
    p_pub.add_argument("--report", type=Path, required=True)

    p_run = sub.add_parser("run-workflow", help="Execute planned real-weights workflow on CUDA")
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--scratch", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "plan":
        raw = args.request if args.request is not None else os.environ.get("DFLASH2_DISTILL_REQUEST", "{}")
        plan = plan_workflow_request(raw, output_dir=args.output)
        print(json.dumps(plan, indent=2))
        return 0
    if args.command == "validate-checkpoint":
        report = validate_exported_checkpoint(
            args.checkpoint,
            target_family=args.target_family,
            require_license=not args.no_require_license,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "extract":
        layer_ids = (
            _parse_target_layer_ids_arg(args.target_layer_ids)
            if args.target_layer_ids is not None
            else _resolve_extraction_target_layer_ids(args.target_family, None)
        )
        domains = [d.strip() for d in args.domains.split(",") if d.strip()]
        manifest = extract_teacher_dataset(
            args.teacher,
            args.output,
            target_family=args.target_family,
            target_layer_ids=layer_ids,
            domains=domains,
            max_prompts_per_domain=args.max_prompts_per_domain,
            max_new_tokens=args.max_new_tokens,
            extract_batch_size=args.extract_batch_size,
            teacher_top_k=args.teacher_top_k,
            seed=args.seed,
            teacher_license=args.teacher_license,
            teacher_repo=args.teacher_repo,
            teacher_revision=args.teacher_revision,
        )
        print(json.dumps({"extracted_samples": len(manifest["samples"])}, indent=2))
        return 0
    if args.command == "train":
        result = train_dflash2_distill(
            args.dataset,
            args.output,
            target_family=args.target_family,
            init_from_draft=args.init_from_draft,
            from_scratch=args.from_scratch,
            draft_license=args.draft_license,
            teacher_repo=args.teacher_repo,
            teacher_revision=args.teacher_revision,
            base_draft_repo=args.base_draft_repo,
            base_draft_revision=args.base_draft_revision,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            kl_weight=args.kl_weight,
            kl_temperature=args.kl_temperature,
            window_stride=args.window_stride,
            max_windows_per_sample=args.max_windows_per_sample,
            pos_decay=args.pos_decay,
            selector_loss_weight=args.selector_loss_weight,
            seed=args.seed,
        )
        if args.summary_out is not None:
            args.summary_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["validation"], indent=2))
        return 0
    if args.command == "publish":
        report = publish_dflash2_checkpoint(
            args.checkpoint,
            args.repo,
            args.message,
            target_family=args.target_family,
            report_path=args.report,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
        return 0
    if args.command == "run-workflow":
        return run_workflow_job(args.output, args.scratch)
    raise DistillError(f"unknown command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
