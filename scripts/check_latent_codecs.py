#!/usr/bin/env python3
"""SW-7000 / ENG-10 / COMP-2 / MEM-4 / DEC-6 structural guard for latent codecs and R2 qualification.

Enforces single-owner latent codecs, `tiling_law` completeness on codec-bearing routes, and
`FeatureClass::Equivalent`-only R2 admission without running Cargo builds or inference compute.

Four classes of regressions are rejected:
1. `deleted-duplicate-codec`: reintroducing removed duplicate files/types
   (`bounded_decode.rs`, `KlDecoderShape`, `bounded_kl_decode`, `conv2d_im2col_elems`,
   `vae_common.rs`, owned Z-Image `DownEncoderBlock`/`UNetMidBlock`/`UpDecoderBlock` shims,
   or duplicate `row_chunked_conv2d` in `wan_causal3d/blocks.rs`).
2. `duplicate-codec-impl` / `duplicate-conv3d`: defining `impl LatentCodec`, `AutoencoderKl2d`,
   `AutoEncoderKL`, `WanCausal3d`, or `*Conv3d` structs outside the canonical shared codec owners
   (`crates/media/mlx-gen/src/codecs/**`, `crates/media/candle-gen/candle-gen/src/codecs/**`) and
   the documented delegate/singleton files — or removing the shared-codec delegation from a
   migrated delegate file.
3. `missing-tiling-law`: registering a `LatentCodecDeclaration` with `codec_id: Some(...)` without
   a non-`None` `tiling_law` (`tiling_law: Some(...)` or `.with_tiling_law(...)`).
4. `non-equivalent-r2-admission`: weakening `BoundedDecodeFeature::class` away from
   `FeatureClass::Equivalent` or weakening `select_equivalent_r2_admission` away from
   `FeatureClass::Equivalent` qualification.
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
IGNORED_DIR_PARTS = frozenset({"vendor", "_vendor", "tests", "examples", "benches", "target", ".git"})

DELETED_DUPLICATE_FILES = frozenset(
    {
        "crates/media/candle-gen/candle-gen/src/bounded_decode.rs",
        "crates/media/mlx-gen/mlx-gen-wan/src/vae_common.rs",
    }
)

FORBIDDEN_LEGACY_SYMBOLS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("KlDecoderShape", re.compile(r"\bKlDecoderShape\b")),
    ("bounded_kl_decode", re.compile(r"\bbounded_kl_decode\b")),
    ("conv2d_im2col_elems", re.compile(r"\bconv2d_im2col_elems\b")),
    ("mod bounded_decode", re.compile(r"\bmod\s+bounded_decode\b")),
    ("mod vae_common", re.compile(r"\bmod\s+vae_common\b")),
)

FORBIDDEN_Z_IMAGE_OWNED_SHIMS = re.compile(
    r"\bstruct\s+(DownEncoderBlock|UNetMidBlock|UpDecoderBlock)\b"
)

CANONICAL_SHARED_PREFIXES = (
    "crates/media/mlx-gen/src/codecs/",
    "crates/media/candle-gen/candle-gen/src/codecs/",
)

# Migrated KL-2D delegates that MUST delegate to shared `AutoencoderKl2d`.
KL2D_DELEGATE_FILES = frozenset(
    {
        "crates/media/candle-gen/candle-gen-chroma/src/vae.rs",
        "crates/media/candle-gen/candle-gen-flux/src/vae/diffusers.rs",
        "crates/media/candle-gen/candle-gen-flux/src/vae/native.rs",
        "crates/media/candle-gen/candle-gen-sd3/src/vae.rs",
        "crates/media/candle-gen/candle-gen-sdxl/src/vae_decoder.rs",
        "crates/media/candle-gen/candle-gen-sdxl/src/unet/vae_encode.rs",
        "crates/media/candle-gen/candle-gen-z-image/src/common.rs",
        "crates/media/mlx-gen/mlx-gen-z-image/src/vae/decoder.rs",
        "crates/media/mlx-gen/mlx-gen-sdxl/src/vae.rs",
    }
)

# Migrated Wan causal-3D delegates that MUST delegate to shared `WanCausal3d` / `wan_causal3d::blocks`.
WAN_DELEGATE_FILES = frozenset(
    {
        "crates/media/candle-gen/candle-gen-qwen-image/src/vae.rs",
        "crates/media/candle-gen/candle-gen-qwen-image-2-1/src/vae.rs",
        "crates/media/candle-gen/candle-gen-wan/src/vae.rs",
        "crates/media/candle-gen/candle-gen-wan/src/vae16.rs",
        "crates/media/candle-gen/candle-gen-wan/src/conv3d.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image/src/vae/mod.rs",
        "crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-wan/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-wan/src/vae22.rs",
    }
)

# Migrated Conv3d facades that MUST route 3-D convs through `causal3d_kit` / `KitCausalConv3d`.
CONV3D_KIT_DELEGATE_FILES = frozenset(
    {
        "crates/media/candle-gen/candle-gen-ltx/src/conv3d.rs",
        "crates/media/candle-gen/candle-gen-minimax-h3/src/vae_encoder.rs",
        "crates/media/candle-gen/candle-gen-mochi/src/conv3d.rs",
        "crates/media/candle-gen/candle-gen-seedvr2/src/conv3d.rs",
        "crates/media/candle-gen/candle-gen-svd/src/conv3d.rs",
        "crates/media/mlx-gen/mlx-gen-ltx/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-minimax-h3/src/vae_encoder.rs",
        "crates/media/mlx-gen/mlx-gen-mochi/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-seedvr2/src/vae.rs",
    }
)

# Documented family-unique singleton `LatentCodec` implementations with no duplicate backend peer.
SINGLETON_CODEC_FILES = frozenset(
    {
        "crates/media/candle-gen/candle-gen-flux2/src/vae.rs",
        "crates/media/candle-gen/candle-gen-flux3/src/autoencoder.rs",
        "crates/media/candle-gen/candle-gen-ltx/src/vae.rs",
        "crates/media/candle-gen/candle-gen-minimax-h3/src/image_vae.rs",
        "crates/media/candle-gen/candle-gen-minimax-h3/src/vae.rs",
        "crates/media/candle-gen/candle-gen-mochi/src/vae.rs",
        "crates/media/candle-gen/candle-gen-pid/src/decoder.rs",
        "crates/media/candle-gen/candle-gen-sana/src/dc_ae.rs",
        "crates/media/candle-gen/candle-gen-seedvr2/src/vae.rs",
        "crates/media/candle-gen/candle-gen-svd/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-flux2/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-flux3/src/autoencoder.rs",
        "crates/media/mlx-gen/mlx-gen-ltx/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-minimax-h3/src/image_vae.rs",
        "crates/media/mlx-gen/mlx-gen-minimax-h3/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-mochi/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-pid/src/decoder.rs",
        "crates/media/mlx-gen/mlx-gen-sana/src/dc_ae.rs",
        "crates/media/mlx-gen/mlx-gen-seedvr2/src/vae.rs",
        "crates/media/mlx-gen/mlx-gen-svd/src/vae.rs",
    }
)

ALLOWED_LATENT_CODEC_FILES = (
    KL2D_DELEGATE_FILES | WAN_DELEGATE_FILES | SINGLETON_CODEC_FILES
)
ALLOWED_CONV3D_FILES = CONV3D_KIT_DELEGATE_FILES | {"crates/media/candle-gen/candle-gen-wan/src/conv3d.rs"}

# Closed allowlist of thin facade/codec structs per delegated KL-2D and Wan file so secondary
# duplicate decoder/encoder/codec structs cannot be introduced alongside the shared import.
EXPECTED_DELEGATE_CODEC_STRUCTS: dict[str, frozenset[str]] = {
    "crates/media/candle-gen/candle-gen-chroma/src/vae.rs": frozenset({"Vae"}),
    "crates/media/candle-gen/candle-gen-flux/src/vae/diffusers.rs": frozenset(
        {"VaeConfig", "AutoEncoderKL"}
    ),
    "crates/media/candle-gen/candle-gen-flux/src/vae/native.rs": frozenset(
        {"Encoder", "AutoEncoder"}
    ),
    "crates/media/candle-gen/candle-gen-sd3/src/vae.rs": frozenset(
        {"VaeConfig", "AutoEncoderKL", "VaeEncoder"}
    ),
    "crates/media/candle-gen/candle-gen-sdxl/src/unet/vae_encode.rs": frozenset(
        {"VaeMomentsEncoder"}
    ),
    "crates/media/candle-gen/candle-gen-sdxl/src/vae_decoder.rs": frozenset(
        {"SdxlVaeDecoder"}
    ),
    "crates/media/candle-gen/candle-gen-z-image/src/common.rs": frozenset(
        {"VaeConfig", "AutoEncoderKL", "VaeEncoder", "ZImageLatentDecoder"}
    ),
    "crates/media/mlx-gen/mlx-gen-sdxl/src/vae.rs": frozenset(
        {"Autoencoder", "SdxlLatentDecoder"}
    ),
    "crates/media/mlx-gen/mlx-gen-z-image/src/vae/decoder.rs": frozenset(
        {"VaeDecoderConfig", "DecoderRef", "Decoder", "Vae"}
    ),
    "crates/media/candle-gen/candle-gen-qwen-image/src/vae.rs": frozenset(
        {"QwenVae", "QwenVaeEncoder"}
    ),
    "crates/media/candle-gen/candle-gen-qwen-image-2-1/src/vae.rs": frozenset(
        {"QwenImage21Vae"}
    ),
    "crates/media/candle-gen/candle-gen-wan/src/vae.rs": frozenset({"WanVae"}),
    "crates/media/candle-gen/candle-gen-wan/src/vae16.rs": frozenset({"WanVae16"}),
    "crates/media/candle-gen/candle-gen-wan/src/conv3d.rs": frozenset(),
    "crates/media/mlx-gen/mlx-gen-qwen-image/src/vae/mod.rs": frozenset({"QwenVae"}),
    "crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/vae.rs": frozenset({"QwenImage21Vae"}),
    "crates/media/mlx-gen/mlx-gen-wan/src/vae.rs": frozenset({"WanVae"}),
    "crates/media/mlx-gen/mlx-gen-wan/src/vae22.rs": frozenset({"Wan22Vae"}),
}

EXPECTED_CONV3D_FACADES: dict[str, frozenset[str]] = {
    "crates/media/candle-gen/candle-gen-ltx/src/conv3d.rs": frozenset(
        {"ZeroPaddedConv3d", "CausalConv3d"}
    ),
    "crates/media/candle-gen/candle-gen-svd/src/conv3d.rs": frozenset({"TemporalConv3d"}),
    "crates/media/candle-gen/candle-gen-wan/src/conv3d.rs": frozenset(),
    **{
        rel: frozenset({"CausalConv3d"})
        for rel in (
            ALLOWED_CONV3D_FILES
            - {
                "crates/media/candle-gen/candle-gen-ltx/src/conv3d.rs",
                "crates/media/candle-gen/candle-gen-svd/src/conv3d.rs",
                "crates/media/candle-gen/candle-gen-wan/src/conv3d.rs",
            }
        )
    },
}

LATENT_CODEC_IMPL = re.compile(r"\bimpl(?:\s*<[^>]*>)?\s+LatentCodec\s+for\b")
CODEC_STRUCT_DEF = re.compile(
    r"\bstruct\s+(AutoencoderKl2d|AutoEncoderKL|WanCausal3d)\b"
)
DELEGATE_CODEC_STRUCT_DEF = re.compile(
    r"\bstruct\s+([A-Za-z0-9_]*(?:Vae|Decoder|Encoder|Codec|Auto[Ee]ncoder|Causal3[dD]|Block)[A-Za-z0-9_]*)\b"
)
CONV3D_STRUCT_DEF = re.compile(r"\bstruct\s+([A-Za-z0-9_]*Conv3[dD])\b")
ROW_CHUNKED_DEF = re.compile(r"\bfn\s+row_chunked_conv2d\b")
CODEC_DECL_START = re.compile(r"\bLatentCodecDeclaration\s*\{")
CODEC_ID_SOME = re.compile(r"\bcodec_id\s*:\s*Some\s*\(")
TILING_LAW_FIELD = re.compile(r"\btiling_law\s*:")
TILING_LAW_NONE = re.compile(r"\btiling_law\s*:\s*None\b")


def _line_no(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _is_canonical_shared(rel: str) -> bool:
    return rel.startswith(CANONICAL_SHARED_PREFIXES)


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


def _check_r2_equivalent_guard(root: Path) -> list[str]:
    violations: list[str] = []
    feature_path = root / "crates/contracts/gen-core/src/feature.rs"
    if feature_path.is_file():
        mask = rust_production_mask(feature_path.read_text(encoding="utf-8"))
        m = re.search(r"impl\s+FeatureSpec\s+for\s+BoundedDecodeFeature\s*\{", mask)
        if m is None:
            violations.append(
                "crates/contracts/gen-core/src/feature.rs: [non-equivalent-r2-admission] "
                "missing `impl FeatureSpec for BoundedDecodeFeature`"
            )
        else:
            body_end = matching_brace(mask, m.end() - 1) + 1
            body = mask[m.start() : body_end]
            cls_match = re.search(
                r"fn\s+class\s*\([^)]*\)\s*->\s*FeatureClass\s*\{\s*([^}]+)\}", body
            )
            if cls_match is None or cls_match.group(1).strip() != "FeatureClass::Equivalent":
                violations.append(
                    "crates/contracts/gen-core/src/feature.rs: [non-equivalent-r2-admission] "
                    "`BoundedDecodeFeature::class()` must return `FeatureClass::Equivalent` (MEM-4 / DEC-8)"
                )
            if "qualify_r2_decode_tiling" not in body:
                violations.append(
                    "crates/contracts/gen-core/src/feature.rs: [non-equivalent-r2-admission] "
                    "`BoundedDecodeFeature` must qualify R2 parameters through `TilingLaw::qualify_r2_decode_tiling`"
                )

    pricing_path = root / "crates/contracts/gen-core/src/memory_strategy/pricing.rs"
    if pricing_path.is_file():
        mask = rust_production_mask(pricing_path.read_text(encoding="utf-8"))
        checks: tuple[tuple[str, tuple[str, ...]], ...] = (
            (
                "validate_equivalent_admission_candidate",
                (
                    "FeatureClass::Equivalent",
                    "changes_quantization_tier",
                    "alters_recipe_trajectory",
                ),
            ),
            ("select_equivalent_only_admission", ("validate_equivalent_admission_candidate",)),
            (
                "qualify_r2_tile_candidate",
                (
                    "FeatureClass::Equivalent",
                    "changes_quantization_tier",
                    "alters_recipe_trajectory",
                    "supports_decode_quality_bound",
                    "MemoryStrategySupport::Implemented",
                    "qualify_r2_decode_tiling",
                    "decode_geometry_policy",
                ),
            ),
            (
                "select_equivalent_r2_admission",
                (
                    "supports_decode_quality_bound",
                    "MemoryStrategySupport::Implemented",
                    "qualify_r2_tile_candidate",
                ),
            ),
        )
        for fn_name, required_tokens in checks:
            fn_match = re.search(rf"\bpub\s+fn\s+{fn_name}\b", mask)
            if fn_match is None:
                violations.append(
                    f"crates/contracts/gen-core/src/memory_strategy/pricing.rs: [non-equivalent-r2-admission] "
                    f"missing `{fn_name}` guard (MEM-4 / DEC-8)"
                )
                continue
            brace = mask.find("{", fn_match.end())
            if brace < 0:
                continue
            body = mask[brace : matching_brace(mask, brace) + 1]
            for token in required_tokens:
                if token not in body:
                    violations.append(
                        f"crates/contracts/gen-core/src/memory_strategy/pricing.rs: [non-equivalent-r2-admission] "
                        f"`{fn_name}` must enforce `{token}` (MEM-4 / DEC-8)"
                    )

    safety_path = root / "crates/contracts/gen-core/src/memory_strategy/safety.rs"
    if safety_path.is_file():
        mask = rust_production_mask(safety_path.read_text(encoding="utf-8"))
        fn_match = re.search(r"\bpub\s+fn\s+qualify_r2_context_against_tiling_law\b", mask)
        if fn_match is None:
            violations.append(
                "crates/contracts/gen-core/src/memory_strategy/safety.rs: [non-equivalent-r2-admission] "
                "missing `qualify_r2_context_against_tiling_law` guard (MEM-4 / DEC-8)"
            )
        else:
            brace = mask.find("{", fn_match.end())
            if brace >= 0:
                body = mask[brace : matching_brace(mask, brace) + 1]
                for token in (
                    "MemoryStrategy::BoundedDecode",
                    "MemoryStrategySupport::Implemented",
                    "qualify_r2_decode_tiling",
                    "decode_geometry_policy",
                ):
                    if token not in body:
                        violations.append(
                            f"crates/contracts/gen-core/src/memory_strategy/safety.rs: [non-equivalent-r2-admission] "
                            f"`qualify_r2_context_against_tiling_law` must enforce `{token}` (MEM-4 / DEC-8)"
                        )
    return violations


def check(root: Path = ROOT) -> list[str]:
    """Return structural violations for duplicate codecs, missing `tiling_law`, or non-equivalent R2."""
    violations: list[str] = []

    for deleted_rel in sorted(DELETED_DUPLICATE_FILES):
        if (root / deleted_rel).exists():
            violations.append(
                f"{deleted_rel}: [deleted-duplicate-codec] removed duplicate codec/tiling file must stay deleted (COMP-2)"
            )

    for rel, path in _iter_rust_files(root / "crates/media", root):
        raw = path.read_text(encoding="utf-8")
        mask = rust_production_mask(raw)

        for sym_label, pat in FORBIDDEN_LEGACY_SYMBOLS:
            m = pat.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [deleted-duplicate-codec] "
                    f"legacy `{sym_label}` must remain deleted (COMP-2)"
                )

        if rel.startswith("crates/media/mlx-gen/mlx-gen-z-image/src/vae/"):
            m = FORBIDDEN_Z_IMAGE_OWNED_SHIMS.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [deleted-duplicate-codec] "
                    f"dead owned shim `struct {m.group(1)}` must not return (`*Ref` only)"
                )

        if rel == "crates/media/candle-gen/candle-gen/src/codecs/wan_causal3d/blocks.rs":
            m = ROW_CHUNKED_DEF.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [deleted-duplicate-codec] "
                    f"`wan_causal3d/blocks.rs` must delegate `chunked_conv2d_budgeted` to `causal3d_kit` instead of duplicating `row_chunked_conv2d`"
                )

        if _is_canonical_shared(rel):
            continue

        # Single-owner check for `LatentCodec` & core KL-2D/Wan codec structs.
        m_impl = LATENT_CODEC_IMPL.search(mask)
        m_struct = CODEC_STRUCT_DEF.search(mask)
        if (m_impl or m_struct) and rel not in ALLOWED_LATENT_CODEC_FILES:
            pos = m_impl.start() if m_impl else m_struct.start()
            what = "impl LatentCodec" if m_impl else f"struct {m_struct.group(1)}"
            violations.append(
                f"{rel}:{_line_no(mask, pos)}: [duplicate-codec-impl] `{what}` outside canonical shared/singleton codec owners (DEC-1(b) / COMP-2)"
            )

        if rel in KL2D_DELEGATE_FILES and "AutoencoderKl2d" not in mask:
            violations.append(
                f"{rel}: [duplicate-codec-impl] migrated KL-2D delegate must delegate to shared `AutoencoderKl2d`"
            )

        if rel in WAN_DELEGATE_FILES and "WanCausal3d" not in mask and "wan_causal3d" not in mask:
            violations.append(
                f"{rel}: [duplicate-codec-impl] migrated Wan delegate must delegate to shared `WanCausal3d` / `wan_causal3d`"
            )

        if rel in EXPECTED_DELEGATE_CODEC_STRUCTS:
            expected_structs = EXPECTED_DELEGATE_CODEC_STRUCTS[rel]
            seen_delegate_structs: set[str] = set()
            for m_dup in DELEGATE_CODEC_STRUCT_DEF.finditer(mask):
                struct_name = m_dup.group(1)
                if struct_name not in expected_structs or struct_name in seen_delegate_structs:
                    violations.append(
                        f"{rel}:{_line_no(mask, m_dup.start())}: [duplicate-codec-impl] "
                        f"secondary/duplicate codec struct `struct {struct_name}` in migrated delegate file (COMP-2)"
                    )
                seen_delegate_structs.add(struct_name)

        # Single-owner check for CausalConv3d / TemporalConv3d structs.
        conv3d_matches = list(CONV3D_STRUCT_DEF.finditer(mask))
        if conv3d_matches:
            if rel not in ALLOWED_CONV3D_FILES:
                first_c3 = conv3d_matches[0]
                violations.append(
                    f"{rel}:{_line_no(mask, first_c3.start())}: [duplicate-conv3d] "
                    f"`{first_c3.group(0)}` outside canonical shared `codecs/` and `causal3d_kit` delegate allowlist (COMP-2)"
                )
            else:
                if rel in CONV3D_KIT_DELEGATE_FILES and "causal3d_kit" not in mask:
                    first_c3 = conv3d_matches[0]
                    violations.append(
                        f"{rel}:{_line_no(mask, first_c3.start())}: [duplicate-conv3d] "
                        f"conv3d facade must delegate to shared `causal3d_kit`"
                    )
                expected_conv3d = EXPECTED_CONV3D_FACADES[rel]
                seen_conv3d: set[str] = set()
                for m_c3 in conv3d_matches:
                    c3_name = m_c3.group(1)
                    if c3_name not in expected_conv3d or c3_name in seen_conv3d:
                        violations.append(
                            f"{rel}:{_line_no(mask, m_c3.start())}: [duplicate-conv3d] "
                            f"secondary/duplicate `*Conv3d` struct `struct {c3_name}` in allowlisted delegate file (COMP-2)"
                        )
                    seen_conv3d.add(c3_name)

    # Check every production `LatentCodecDeclaration` with `codec_id: Some(...)` carries `tiling_law`.
    for rel, path in _iter_rust_files(root / "crates", root):
        raw = path.read_text(encoding="utf-8")
        if "LatentCodecDeclaration" not in raw:
            continue
        mask = rust_production_mask(raw)
        for m in CODEC_DECL_START.finditer(mask):
            if mask[: m.start()].rstrip().endswith("->"):
                continue
            open_brace = m.end() - 1
            try:
                close_brace = matching_brace(mask, open_brace)
            except ValueError:
                continue
            literal = mask[m.start() : close_brace + 1]
            if CODEC_ID_SOME.search(literal) is None:
                continue
            trailing = mask[close_brace + 1 : close_brace + 160]
            has_inline_law = (
                TILING_LAW_FIELD.search(literal) is not None
                and TILING_LAW_NONE.search(literal) is None
            )
            has_builder_law = ".with_tiling_law(" in trailing
            if not (has_inline_law or has_builder_law):
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [missing-tiling-law] "
                    "`LatentCodecDeclaration` with `codec_id: Some(...)` must declare `tiling_law` (MEM-1)"
                )

    violations.extend(_check_r2_equivalent_guard(root))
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
            "Latent codec & R2 qualification guard OK "
            "(single-owner codecs, complete tiling_law, FeatureClass::Equivalent R2 admission)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
