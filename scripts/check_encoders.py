#!/usr/bin/env python3
"""SW-7005 / ENG-11 / COMP-1 / DEC-6 structural guard for text encoders and vision towers.

Enforces single-owner causal text encoders (`mlx-llm`/`candle-llm`), shared L2 T5/UMT5 and
CLIP/OpenCLIP text+vision towers (`crates/media/{mlx-gen,candle-gen/candle-gen}/src/towers/**`),
shared L1 Qwen-VL vision towers, zero production `candle_transformers::models::{t5, clip,
stable_diffusion::clip}` imports in `crates/media/**`, and L0 `TapPolicy` / L1 `encode_taps`
contract completeness — using pure static source inspection with zero model execution or
source-hash/measurement gates.

Four classes of regressions are rejected:
1. `deleted-duplicate-encoder`: reintroducing deleted duplicate encoder/vision files or legacy
   symbols (`mlx-gen/src/text_decoder.rs`, `*_gen/src/qwen3_vl/*`, family-local
   `text_encoder/{layer,attention,mlp}.rs` or `text_encoder/vision/{attention,block,transformer,mlp}.rs`,
   `Qwen3TextDecoderLayer`, `Qwen3TextAttention`, `Qwen3TextConfig`, `StreamedLayer`,
   `mod text_decoder`, `mod qwen3_vl`).
2. `duplicate-encoder-block`: defining family-local text-encoder or shared vision-tower
   transformer block structs outside canonical owners (`crates/llm/{mlx,candle}-llm/**`,
   `crates/media/{mlx-gen,candle-gen/candle-gen}/src/towers/**`) and the closed documented
   exception allowlist (`sensenova` dual-path MoT backbone; singletons `flux2` Pixtral, `pulid`
   EVA02-CLIP, `depth` DINOv2, `body` ViTPose+Sapiens+HybrIK, `sam2` Hiera, `sam3` ViT) — or
   dropping canonical shared-owner delegation from a migrated delegate file.
3. `forbidden-candle-transformers-encoder`: importing `candle_transformers::models::{t5, clip,
   stable_diffusion::clip}` in production code under `crates/media/**` (ignoring `#[cfg(test)]`).
4. `missing-tap-policy-contract`: removing L0 `TapPolicy` contract types/methods in
   `crates/contracts/core-llm/src/tap.rs` or `fn encode_taps*` in `mlx-llm` / `candle-llm`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from check_attention_op import matching_brace, rust_production_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIR_PARTS = frozenset(
    {"vendor", "_vendor", "tests", "examples", "benches", "target", ".git"}
)

DELETED_DUPLICATE_FILES = frozenset(
    {
        "crates/media/mlx-gen/src/text_decoder.rs",
        "crates/media/mlx-gen/src/qwen3_vl/mod.rs",
        "crates/media/mlx-gen/src/qwen3_vl/preprocess.rs",
        "crates/media/candle-gen/candle-gen/src/qwen3_vl/mod.rs",
        "crates/media/candle-gen/candle-gen/src/qwen3_vl/preprocess.rs",
        "crates/media/candle-gen/candle-gen/src/qwen3_vl/weights.rs",
        "crates/media/candle-gen/candle-gen-bernini/src/vision.rs",
        "crates/media/candle-gen/candle-gen-qwen-image/src/vision.rs",
        "crates/media/mlx-gen/mlx-gen-bernini/src/vision.rs",
        "crates/media/mlx-gen/mlx-gen-flux2/src/text_encoder/attention.rs",
        "crates/media/mlx-gen/mlx-gen-flux2/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-ideogram/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-krea/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-minimax-h3/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/attention.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/mlp.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/attention.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/block.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/grid.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/merger.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/mlp.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/mod.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/patch_embed.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision/transformer.rs",
        "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/attention.rs",
        "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/layer.rs",
        "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/mlp.rs",
    }
)

FORBIDDEN_FAMILY_ENCODER_PATH = re.compile(
    r"^crates/media/(?:mlx-gen/mlx-gen-[^/]+|candle-gen/candle-gen-[^/]+)/src/"
    r"(?:text_encoder/(?:layer|attention|mlp)\.rs|"
    r"text_encoder/vision/(?:attention|block|transformer|mlp)\.rs)$"
)

FORBIDDEN_LEGACY_SYMBOLS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Qwen3TextDecoderLayer", re.compile(r"\bQwen3TextDecoderLayer\b")),
    ("Qwen3TextAttention", re.compile(r"\bQwen3TextAttention\b")),
    ("Qwen3TextConfig", re.compile(r"\bQwen3TextConfig\b")),
    ("StreamedLayer", re.compile(r"\bstruct\s+StreamedLayer\b")),
    ("mod text_decoder", re.compile(r"\bmod\s+text_decoder\b")),
    ("mod qwen3_vl", re.compile(r"\bmod\s+qwen3_vl\b")),
)

CANONICAL_OWNER_PREFIXES = (
    "crates/llm/mlx-llm/",
    "crates/llm/candle-llm/",
    "crates/media/mlx-gen/src/towers/",
    "crates/media/candle-gen/candle-gen/src/towers/",
)

# Closed, explicitly documented exception allowlist (essential non-encoder/singleton architectures):
#   - `sensenova`: dual-path Mixture-of-Transformers (MoT) unified understanding+generation
#     backbone (`qwen3.rs`) + Neo patch embedder (`vision.rs`) — not a standalone text encoder.
#   - `flux2`: singleton Pixtral vision tower for Mistral3 caption upsampling.
#   - `pulid`: singleton EVA02-CLIP vision tower (2D vision RoPE + SwiGLU).
#   - `depth`: singleton DINOv2 depth vision backbone.
#   - `body`: singleton ViTPose, Sapiens, and HybrIK pose/normal vision backbones.
#   - `sam2` / `sam3`: singleton Hiera / windowed+global RoPE ViT segmentation vision backbones.
ESSENTIAL_EXCEPTION_PREFIXES = (
    "crates/media/mlx-gen/mlx-gen-sensenova/src/qwen3.rs",
    "crates/media/mlx-gen/mlx-gen-sensenova/src/vision.rs",
    "crates/media/candle-gen/candle-gen-sensenova/src/qwen3.rs",
    "crates/media/candle-gen/candle-gen-sensenova/src/vision.rs",
    "crates/media/mlx-gen/mlx-gen-flux2/src/vision/",
    "crates/media/candle-gen/candle-gen-flux2/src/vision.rs",
    "crates/media/mlx-gen/mlx-gen-pulid/src/eva_clip/",
    "crates/media/candle-gen/candle-gen-pulid/src/eva_clip/",
    "crates/media/mlx-gen/mlx-gen-depth/src/backbone.rs",
    "crates/media/candle-gen/candle-gen-depth/src/backbone.rs",
    "crates/media/mlx-gen/mlx-gen-body/src/vitpose.rs",
    "crates/media/mlx-gen/mlx-gen-body/src/sapiens.rs",
    "crates/media/mlx-gen/mlx-gen-body/src/hybrik.rs",
    "crates/media/candle-gen/candle-gen-body/src/vitpose.rs",
    "crates/media/candle-gen/candle-gen-body/src/sapiens.rs",
    "crates/media/candle-gen/candle-gen-body/src/hybrik.rs",
    "crates/media/mlx-gen/mlx-gen-sam2/src/hiera.rs",
    "crates/media/mlx-gen/mlx-gen-sam2/src/image_encoder.rs",
    "crates/media/mlx-gen/mlx-gen-sam3/src/vision.rs",
    "crates/media/candle-gen/candle-gen-sam3/src/vision.rs",
)

# Encoder-specific transformer block / layer / tower struct names that MUST live only inside
# canonical owners (`crates/llm/{mlx,candle}-llm/**`, `crates/media/.../src/towers/**`) or the
# closed essential exception allowlist above.
FORBIDDEN_ENCODER_BLOCK_STRUCT = re.compile(
    r"\bstruct\s+("
    r"(?:T5|Umt5)(?:Block|Attention|FeedForward|LayerFF|LayerSelfAttention|LayerNorm)|"
    r"Clip(?:Text|Vision)?(?:Layer|Block|Attention|Mlp|Embeddings)|"
    r"(?:Qwen(?:25|2_5|3|35|3VL)?|Gemma[234]?|ChatGlm|Mistral)(?:Text|Vision)?(?:Decoder)?(?:Layer|Block|Attention|Mlp)|"
    r"(?:TextEncoder|TextDecoder|Vision)(?:Transformer)?(?:Layer|Block|Attention|Mlp)|"
    r"(?:Qwen(?:25|3|35|3VL)VisionModel|ClipTextTower|ClipVisionTower)"
    r")\b"
)

# Struct pattern checked inside migrated encoder/vision delegate files to prevent local
# transformer block reintroduction alongside canonical imports.
DELEGATE_BLOCK_STRUCT = re.compile(
    r"\bstruct\s+([A-Za-z0-9_]*(?:Block|Layer|Attention|Mlp|FeedForward)[A-Za-z0-9_]*)\b"
)

# Pure header/pricing metadata structs legitimately living in migrated encoder modules (no forward
# graph or transformer math).
ALLOWED_DELEGATE_METADATA_STRUCTS: dict[str, frozenset[str]] = {
    "crates/media/mlx-gen/mlx-gen-sdxl/src/text_encoder.rs": frozenset({"ClipLayerPrice"}),
    "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/stream.rs": frozenset(
        {"LayerPricingMeta"}
    ),
}

# Migrated delegate files -> required canonical owner token(s) (at least one must appear in
# production source so removing the shared-owner delegation fails closed).
MIGRATED_DELEGATE_FILES: dict[str, tuple[str, ...]] = {
    # Causal text encoders (L1 `mlx-llm` / `candle-llm`)
    "crates/media/mlx-gen/mlx-gen-anima/src/text_encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-anima/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-bernini/src/qwen2_5_vl.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-bernini/src/qwen2_5_vl.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-flux2/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-flux2/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-flux3/src/text_encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-flux3/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-ideogram/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-ideogram/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-iris/src/text_encoder.rs": ("CausalLm", "DecoderLayer"),
    "crates/media/candle-gen/candle-gen-iris/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-joycaption/src/model.rs": ("joycaption", "JoyCaptionModel"),
    "crates/media/candle-gen/candle-gen-joycaption/src/lib.rs": ("joycaption", "JoyCaptionModel"),
    "crates/media/mlx-gen/mlx-gen-kolors/src/chatglm3.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-kolors/src/chatglm3.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-krea/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-krea/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-ltx/src/gemma.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-ltx/src/gemma.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-ltx/src/gemma4_te.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-ltx/src/gemma4_te.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-minimax-h3/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-minimax-h3/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-moss-image/src/text_encoder.rs": ("Qwen35Model",),
    "crates/media/candle-gen/candle-gen-moss-image/src/text_encoder.rs": ("Qwen35Model",),
    "crates/media/mlx-gen/mlx-gen-pid/src/gemma2.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-pid/src/gemma2.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-qwen-image/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/text_encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-qwen-image-2-1/src/text_encoder.rs": ("CausalLm",),
    "crates/media/mlx-gen/mlx-gen-sana/src/text_encoder.rs": ("Gemma2",),
    "crates/media/candle-gen/candle-gen-sana/src/text_encoder.rs": ("Gemma2",),
    "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/encoder.rs": ("CausalLm",),
    "crates/media/candle-gen/candle-gen-z-image/src/text_encoder.rs": ("CausalLm",),
    # Shared L1 Qwen-VL vision tower delegates
    "crates/media/mlx-gen/mlx-gen-qwen-image/src/text_encoder/vision_language.rs": (
        "Qwen25VisionModel",
    ),
    "crates/media/candle-gen/candle-gen-qwen-image/src/vision_language.rs": (
        "Qwen25VisionModel",
    ),
    "crates/media/mlx-gen/mlx-gen-krea/src/text_encoder/mod.rs": ("Qwen3VLVisionModel",),
    "crates/media/candle-gen/candle-gen-krea/src/vision.rs": (
        "Qwen35VisionModel",
        "Qwen3VLVisionModel",
    ),
    "crates/media/mlx-gen/mlx-gen-minimax-h3/src/text_encoder/mod.rs": ("Qwen3VLVisionModel",),
    "crates/media/candle-gen/candle-gen-minimax-h3/src/text_encoder/mod.rs": (
        "Qwen35VisionModel",
        "Qwen3VLVisionModel",
    ),
    # Shared L2 T5 / UMT5 delegates
    "crates/media/mlx-gen/mlx-gen-chroma/src/text.rs": ("towers::t5", "T5TextEncoder"),
    "crates/media/candle-gen/candle-gen-chroma/src/text.rs": ("towers::t5", "T5Encoder"),
    "crates/media/mlx-gen/mlx-gen-mochi/src/text_encoder.rs": ("towers::t5", "T5TextEncoder"),
    "crates/media/candle-gen/candle-gen-mochi/src/text_encoder.rs": (
        "towers::t5",
        "text_encoder::T5Encoder",
        "T5Encoder",
    ),
    "crates/media/mlx-gen/mlx-gen-wan/src/text_encoder.rs": ("towers::t5", "T5TextEncoder"),
    "crates/media/candle-gen/candle-gen-wan/src/text_encoder.rs": ("towers::t5", "T5Encoder"),
    # Shared L2 CLIP / OpenCLIP text & vision delegates
    "crates/media/mlx-gen/mlx-gen-clip/src/lib.rs": ("towers::clip_text", "towers::clip_vision"),
    "crates/media/candle-gen/candle-gen-clip/src/lib.rs": (
        "towers::clip_text",
        "ClipVisionEncoder",
    ),
    "crates/media/mlx-gen/mlx-gen-flux/src/text_encoder.rs": ("towers::t5", "towers::clip_text"),
    "crates/media/mlx-gen/mlx-gen-flux/src/image_encoder.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/candle-gen/candle-gen-flux/src/ip_image_encoder.rs": ("ClipVisionEncoder",),
    "crates/media/mlx-gen/mlx-gen-sam3/src/text.rs": ("towers::clip_text", "ClipTextTower"),
    "crates/media/candle-gen/candle-gen-sam3/src/text.rs": ("towers::clip_text", "ClipTextTower"),
    "crates/media/mlx-gen/mlx-gen-scail2/src/clip.rs": ("towers::clip_vision", "ClipVisionTower"),
    "crates/media/candle-gen/candle-gen-scail2/src/clip.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/mlx-gen/mlx-gen-sd3/src/text.rs": ("towers::t5", "ClipTextEncoder"),
    "crates/media/candle-gen/candle-gen-sd3/src/conditioning.rs": (
        "towers::t5",
        "towers::clip_text",
    ),
    "crates/media/mlx-gen/mlx-gen-sdxl/src/text_encoder.rs": (
        "towers::clip_text",
        "ClipTextTower",
    ),
    "crates/media/candle-gen/candle-gen-sdxl/src/clip.rs": (
        "towers::clip_text",
        "ClipTextTower",
    ),
    "crates/media/mlx-gen/mlx-gen-sdxl/src/vision_encoder.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/candle-gen/candle-gen-sdxl/src/vision_encoder.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/mlx-gen/mlx-gen-svd/src/image_encoder.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/candle-gen/candle-gen-svd/src/image_encoder.rs": (
        "towers::clip_vision",
        "ClipVisionTower",
    ),
    "crates/media/candle-gen/candle-gen/src/text_encoder.rs": (
        "towers::clip_text",
        "towers::t5",
    ),
}

# `candle_transformers::models::{t5, clip, stable_diffusion::clip}` production bans in crates/media.
CANDLE_TRANSFORMERS_DIRECT_BAN = re.compile(
    r"\bcandle_transformers\s*::\s*models\s*::\s*(?:t5|clip|stable_diffusion\s*::\s*clip)\b"
)
CANDLE_TRANSFORMERS_MODELS_GROUP = re.compile(
    r"\bcandle_transformers\s*::\s*models\s*::\s*\{"
)
CANDLE_TRANSFORMERS_SD_GROUP = re.compile(
    r"\bcandle_transformers\s*::\s*models\s*::\s*stable_diffusion\s*::\s*\{"
)

REQUIRED_TAP_CONTRACT_SYMBOLS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pub struct TapPolicy", re.compile(r"\bpub\s+struct\s+TapPolicy\b")),
    ("pub enum TapLayers", re.compile(r"\bpub\s+enum\s+TapLayers\b")),
    ("pub enum FinalNormPolicy", re.compile(r"\bpub\s+enum\s+FinalNormPolicy\b")),
    ("pub enum TapCombine", re.compile(r"\bpub\s+enum\s+TapCombine\b")),
    ("pub enum TapMaskMode", re.compile(r"\bpub\s+enum\s+TapMaskMode\b")),
    ("pub struct ResolvedTapPlan", re.compile(r"\bpub\s+struct\s+ResolvedTapPlan\b")),
    ("pub struct EncoderLoadOptions", re.compile(r"\bpub\s+struct\s+EncoderLoadOptions\b")),
    ("pub fn resolve", re.compile(r"\bpub\s+fn\s+resolve\b")),
)

REQUIRED_ENCODE_TAPS_FNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pub fn encode_taps", re.compile(r"\bpub\s+fn\s+encode_taps\b")),
    ("pub fn encode_taps_at", re.compile(r"\bpub\s+fn\s+encode_taps_at\b")),
    ("pub fn encode_taps_from_embeds", re.compile(r"\bpub\s+fn\s+encode_taps_from_embeds\b")),
)


def _line_no(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _is_canonical_owner(rel: str) -> bool:
    return rel.startswith(CANONICAL_OWNER_PREFIXES)


def _is_essential_exception(rel: str) -> bool:
    return rel.startswith(ESSENTIAL_EXCEPTION_PREFIXES)


def _iter_rust_files(base: Path, root: Path) -> list[tuple[str, Path]]:
    if not base.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for path in sorted(base.rglob("*.rs")):
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIR_PARTS for part in rel_parts):
            continue
        if path.name == "tests.rs" or path.name.endswith("_tests.rs"):
            continue
        out.append((path.relative_to(root).as_posix(), path))
    return out


def _check_forbidden_candle_transformers(rel: str, mask: str) -> list[str]:
    violations: list[str] = []
    for m in CANDLE_TRANSFORMERS_DIRECT_BAN.finditer(mask):
        violations.append(
            f"{rel}:{_line_no(mask, m.start())}: [forbidden-candle-transformers-encoder] "
            f"production `{m.group(0)}` import is forbidden; use shared `candle_gen::towers` (ENG-11 / COMP-1)"
        )
    for m in CANDLE_TRANSFORMERS_MODELS_GROUP.finditer(mask):
        open_brace = m.end() - 1
        try:
            close_brace = matching_brace(mask, open_brace)
        except ValueError:
            continue
        group_body = mask[open_brace + 1 : close_brace]
        for forbidden_tok in ("t5", "clip"):
            if re.search(rf"(?<![A-Za-z0-9_]){forbidden_tok}(?![A-Za-z0-9_])", group_body):
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [forbidden-candle-transformers-encoder] "
                    f"production `candle_transformers::models::{{..., {forbidden_tok}, ...}}` import is forbidden; "
                    f"use shared `candle_gen::towers` (ENG-11 / COMP-1)"
                )
    for m in CANDLE_TRANSFORMERS_SD_GROUP.finditer(mask):
        open_brace = m.end() - 1
        try:
            close_brace = matching_brace(mask, open_brace)
        except ValueError:
            continue
        group_body = mask[open_brace + 1 : close_brace]
        if re.search(r"(?<![A-Za-z0-9_])clip(?![A-Za-z0-9_])", group_body):
            violations.append(
                f"{rel}:{_line_no(mask, m.start())}: [forbidden-candle-transformers-encoder] "
                "production `candle_transformers::models::stable_diffusion::{..., clip, ...}` import is forbidden; "
                "use shared `candle_gen::towers::clip_text` (ENG-11 / COMP-1)"
            )
    return violations


def _check_tap_policy_contracts(root: Path) -> list[str]:
    violations: list[str] = []

    tap_rel = "crates/contracts/core-llm/src/tap.rs"
    tap_path = root / tap_rel
    if tap_path.is_file():
        mask = rust_production_mask(tap_path.read_text(encoding="utf-8"))
        for label, pat in REQUIRED_TAP_CONTRACT_SYMBOLS:
            if pat.search(mask) is None:
                violations.append(
                    f"{tap_rel}: [missing-tap-policy-contract] missing L0 contract `{label}` (ENG-11 / COMP-1)"
                )

    for llm_rel in (
        "crates/llm/mlx-llm/src/models/llama.rs",
        "crates/llm/candle-llm/src/models/llama.rs",
    ):
        llm_path = root / llm_rel
        if llm_path.is_file():
            mask = rust_production_mask(llm_path.read_text(encoding="utf-8"))
            for label, pat in REQUIRED_ENCODE_TAPS_FNS:
                if pat.search(mask) is None:
                    violations.append(
                        f"{llm_rel}: [missing-tap-policy-contract] missing `{label}` on `CausalLm` (ENG-11 / COMP-1)"
                    )

    return violations


def check(root: Path = ROOT) -> list[str]:
    """Return structural violations for duplicate encoders/towers, forbidden candle_transformers
    imports, or weakened L0/L1 TapPolicy contracts."""
    violations: list[str] = []

    for deleted_rel in sorted(DELETED_DUPLICATE_FILES):
        if (root / deleted_rel).exists():
            violations.append(
                f"{deleted_rel}: [deleted-duplicate-encoder] "
                "removed duplicate encoder/vision file must stay deleted (ENG-11 / COMP-1)"
            )

    for rel, path in _iter_rust_files(root / "crates/media", root):
        if FORBIDDEN_FAMILY_ENCODER_PATH.match(rel) and rel not in DELETED_DUPLICATE_FILES:
            violations.append(
                f"{rel}: [deleted-duplicate-encoder] "
                "family-local text-encoder/vision transformer module path is forbidden; delegate to `mlx-llm`/`candle-llm` or `towers/` (ENG-11 / COMP-1)"
            )

        raw = path.read_text(encoding="utf-8")
        mask = rust_production_mask(raw)

        for sym_label, pat in FORBIDDEN_LEGACY_SYMBOLS:
            m = pat.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [deleted-duplicate-encoder] "
                    f"legacy `{sym_label}` must remain deleted (ENG-11 / COMP-1)"
                )

        violations.extend(_check_forbidden_candle_transformers(rel, mask))

        if _is_canonical_owner(rel) or _is_essential_exception(rel):
            continue

        # Reject encoder-specific transformer block / tower structs anywhere outside canonical
        # owners and the closed essential exception allowlist.
        for m_blk in FORBIDDEN_ENCODER_BLOCK_STRUCT.finditer(mask):
            violations.append(
                f"{rel}:{_line_no(mask, m_blk.start())}: [duplicate-encoder-block] "
                f"`struct {m_blk.group(1)}` outside canonical owners (`crates/llm/{{mlx,candle}}-llm`, `towers/`) and exception allowlist (ENG-11 / COMP-1)"
            )

        # For every migrated delegate file, reject any local block/layer/attention/mlp struct
        # (other than pure metadata/pricing structs) and require canonical owner delegation.
        if rel in MIGRATED_DELEGATE_FILES:
            allowed_meta = ALLOWED_DELEGATE_METADATA_STRUCTS.get(rel, frozenset())
            for m_del in DELEGATE_BLOCK_STRUCT.finditer(mask):
                struct_name = m_del.group(1)
                if struct_name not in allowed_meta:
                    violations.append(
                        f"{rel}:{_line_no(mask, m_del.start())}: [duplicate-encoder-block] "
                        f"local transformer block struct `struct {struct_name}` in migrated encoder delegate file (ENG-11 / COMP-1)"
                    )

            required_owners = MIGRATED_DELEGATE_FILES[rel]
            if not any(tok in mask for tok in required_owners):
                owners_display = " / ".join(f"`{t}`" for t in required_owners)
                violations.append(
                    f"{rel}: [duplicate-encoder-block] "
                    f"migrated encoder delegate must reference canonical shared owner ({owners_display})"
                )

    violations.extend(_check_tap_policy_contracts(root))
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
            "Encoder & vision-tower guard OK "
            "(single-owner LLM/L2 towers, zero production candle_transformers T5/CLIP imports, L0/L1 TapPolicy contracts)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
