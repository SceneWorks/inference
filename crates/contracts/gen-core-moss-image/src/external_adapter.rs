//! Reading MOSS adapters that SceneWorks did not write. Trainers and conversion scripts disagree on
//! key prefixes, factor names and whether `q`/`k`/`v` are one fused projection, but not on the
//! transformer they adapt. [`external_adapter_plan`] maps every tensor of such a file onto the
//! split transformer both backends load, from header facts alone. A tensor it cannot place is an
//! error: an adapter is never applied in part.
use gen_core::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

use crate::moss_image_training::lokr_layout;

/// Module-path prefixes trainers add, outermost first.
const DOTTED_PREFIXES: [&str; 5] = [
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
];
/// Prefixes of the kohya convention, which also writes the module path with `_` for `.`.
const FLATTENED_PREFIXES: [&str; 3] = ["lora_unet_", "lora_transformer_", "lycoris_"];
const DOWN: &str = "lora_A.weight";
const UP: &str = "lora_B.weight";
const ALPHA: &str = "alpha";
/// File spelling of each supported factor, longest first where one is another's suffix.
const FACTORS: [(&str, &str); 15] = [
    (".lora_A.default.weight", DOWN),
    (".lora_B.default.weight", UP),
    (".lora_A.weight", DOWN),
    (".lora_B.weight", UP),
    (".lora_down.weight", DOWN),
    (".lora_up.weight", UP),
    (".lora.down.weight", DOWN),
    (".lora.up.weight", UP),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w1", "lokr_w1"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_w2", "lokr_w2"),
    (".alpha", ALPHA),
];
const FUSED: &str = ".proj.qkv";
const SPLIT: [&str; 3] = [".proj.q", ".proj.k", ".proj.v"];

fn refuse(message: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("external MOSS adapter: {message}"))
}

/// A contiguous range: first index and length.
pub type Span = (usize, usize);

/// The tensors, by the file's own keys, of one projection's residual.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExternalFactors {
    Lora {
        down: String,
        up: String,
        /// Rows of `up` that belong to this projection, when the file fuses q, k and v.
        up_rows: Option<Span>,
        rank: usize,
    },
    Lokr {
        /// `lokr_*` factor name to file key.
        factors: BTreeMap<String, String>,
        /// Rows of the first Kronecker factor that reach this projection, when q, k and v are fused.
        first_rows: Option<Span>,
        /// Output rows of the product of those factors that belong to this projection. `None` when
        /// the product is exactly the projection.
        output_rows: Option<Span>,
        /// Inner rank that alpha is relative to; `None` when both factors are stored whole.
        inner: Option<usize>,
    },
}
/// One adapted projection of the split transformer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalResidual {
    pub path: String,
    pub factors: ExternalFactors,
    /// File key of this target's own alpha scalar.
    pub alpha: Option<String>,
}
impl ExternalResidual {
    /// Multiplier of the raw factor product before the user's strength. A target's own alpha wins
    /// over the file-level one, and a missing alpha means an unscaled residual. LoKr stored as two
    /// whole factors has no rank, so trainers write a placeholder alpha there that is not applied.
    pub fn scale(&self, tensor_alpha: Option<f32>, global_alpha: Option<f32>) -> Result<f32> {
        let rank = match &self.factors {
            ExternalFactors::Lora { rank, .. } => *rank,
            ExternalFactors::Lokr {
                inner: Some(inner), ..
            } => *inner,
            ExternalFactors::Lokr { inner: None, .. } => return Ok(1.0),
        } as f32;
        Ok(
            crate::moss_image_training::external_lora_alpha(tensor_alpha, global_alpha, rank)?
                / rank,
        )
    }
}

fn split_factor(name: &str) -> Result<(&str, &'static str)> {
    for (suffix, factor) in FACTORS {
        if let Some(module) = name.strip_suffix(suffix) {
            return Ok((module, factor));
        }
    }
    Err(
        if name.contains("dora_scale") || name.contains("lora_magnitude_vector") {
            refuse(format!("{name} is a DoRA tensor; DoRA is not supported"))
        } else {
            refuse(format!("unknown tensor {name}"))
        },
    )
}

/// The transformer path a file's module name refers to, with q, k and v possibly still fused.
fn module_path(module: &str, targets: &BTreeSet<String>) -> Option<String> {
    for prefix in FLATTENED_PREFIXES {
        if let Some(flat) = module.strip_prefix(prefix) {
            return targets
                .iter()
                .find(|path| path.replace('.', "_") == flat)
                .cloned();
        }
    }
    let mut path = module;
    loop {
        if targets.contains(path) {
            return Some(path.to_owned());
        }
        path = DOTTED_PREFIXES
            .iter()
            .find_map(|prefix| path.strip_prefix(prefix))?;
    }
}

/// Place every tensor of an external adapter. `tensors` are the file's names and shapes; `shapes`
/// maps each adaptable projection to `(output, input)`.
pub fn external_adapter_plan(
    tensors: &[(String, Vec<usize>)],
    shapes: &BTreeMap<String, (usize, usize)>,
) -> Result<Vec<ExternalResidual>> {
    if tensors.is_empty() {
        return Err(refuse("the file holds no tensors"));
    }
    let mut targets: BTreeSet<String> = shapes.keys().cloned().collect();
    targets.extend(
        shapes
            .keys()
            .filter_map(|path| path.strip_suffix(SPLIT[0]))
            .map(|block| format!("{block}{FUSED}")),
    );
    // Path to factor name to (file key, shape).
    let mut groups = BTreeMap::<String, BTreeMap<&'static str, (String, Vec<usize>)>>::new();
    for (name, shape) in tensors {
        let (module, factor) = split_factor(name)?;
        let path = module_path(module, &targets)
            .ok_or_else(|| refuse(format!("{name} targets an unknown transformer projection")))?;
        // Two spellings of one factor must not shadow each other: one supplied tensor would be
        // dropped while the adapter still reported success.
        if let Some((previous, _)) = groups
            .entry(path.clone())
            .or_default()
            .insert(factor, (name.clone(), shape.clone()))
        {
            return Err(refuse(format!(
                "tensors {previous} and {name} name the same factor {path}.{factor}"
            )));
        }
    }
    let fused: BTreeSet<String> = groups
        .keys()
        .filter_map(|path| path.strip_suffix(FUSED))
        .map(str::to_owned)
        .collect();
    let mut plan = Vec::new();
    for (path, group) in groups {
        if let Some(block) = path.strip_suffix(FUSED) {
            let parts = SPLIT.map(|part| format!("{block}{part}"));
            let part_shapes = parts
                .iter()
                .map(|part| shapes.get(part).copied())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    refuse(format!("{path} targets an unknown transformer projection"))
                })?;
            let input = part_shapes[0].1;
            if part_shapes.iter().any(|shape| shape.1 != input) {
                return Err(refuse(format!("{path} cannot be split into q, k and v")));
            }
            let output = part_shapes.iter().map(|shape| shape.0).sum();
            let mut start = 0;
            for (part, (rows, _)) in parts.into_iter().zip(part_shapes) {
                plan.push(residual(
                    part,
                    &path,
                    &group,
                    (output, input),
                    Some((start, rows)),
                )?);
                start += rows;
            }
            continue;
        }
        let split_of_fused = SPLIT
            .iter()
            .find_map(|part| path.strip_suffix(part))
            .is_some_and(|block| fused.contains(block));
        if split_of_fused {
            // ai-toolkit leaves alphas for q, k and v behind after training them as one `qkv`.
            if group.keys().all(|factor| *factor == ALPHA) {
                continue;
            }
            return Err(refuse(format!(
                "{path} is adapted both on its own and through a fused qkv"
            )));
        }
        let shape = shapes[&path];
        plan.push(residual(path.clone(), &path, &group, shape, None)?);
    }
    if plan.is_empty() {
        return Err(refuse("the file adapts no transformer projection"));
    }
    Ok(plan)
}

fn residual(
    path: String,
    source: &str,
    group: &BTreeMap<&'static str, (String, Vec<usize>)>,
    (output, input): (usize, usize),
    part: Option<Span>,
) -> Result<ExternalResidual> {
    let alpha = match group.get(ALPHA) {
        Some((key, shape)) if shape.iter().product::<usize>() != 1 => {
            return Err(refuse(format!("{key} must be one number")))
        }
        other => other.map(|(key, _)| key.clone()),
    };
    let lora = group.contains_key(DOWN) || group.contains_key(UP);
    let lokr: BTreeMap<String, Vec<usize>> = group
        .iter()
        .filter(|(factor, _)| factor.starts_with("lokr_"))
        .map(|(factor, (_, shape))| ((*factor).to_owned(), shape.clone()))
        .collect();
    let factors = match (lora, lokr.is_empty()) {
        (true, true) => {
            let (Some((down, a)), Some((up, b))) = (group.get(DOWN), group.get(UP)) else {
                return Err(refuse(format!(
                    "{source} has only one of its two LoRA matrices"
                )));
            };
            let rank = a.first().copied().unwrap_or(0);
            if rank == 0 || *a != [rank, input] || *b != [output, rank] {
                return Err(refuse(format!(
                    "{source} has LoRA shapes {a:?} and {b:?}, which do not fit a {output}x{input} \
                     projection"
                )));
            }
            ExternalFactors::Lora {
                down: down.clone(),
                up: up.clone(),
                up_rows: part,
                rank,
            }
        }
        (false, false) => {
            let layout = lokr_layout(&lokr, output, input)?;
            let (first_rows, output_rows) = part.map_or((None, None), |(start, rows)| {
                // Output row i of kron(first, second) is row i / second.rows of `first`, so a
                // projection needs only the rows of `first` its own rows fall in. They need not
                // start or end on its boundary.
                let block = layout.second.rows;
                let from = start / block;
                let count = (start + rows).div_ceil(block) - from;
                let offset = start - from * block;
                (
                    Some((from, count)),
                    (count * block != rows).then_some((offset, rows)),
                )
            });
            ExternalFactors::Lokr {
                factors: lokr
                    .keys()
                    .map(|factor| (factor.clone(), group[factor.as_str()].0.clone()))
                    .collect(),
                first_rows,
                output_rows,
                inner: layout.second.inner.or(layout.first.inner),
            }
        }
        (true, false) => return Err(refuse(format!("{source} mixes LoRA and LoKr factors"))),
        (false, true) => return Err(refuse(format!("{source} has an alpha but no weights"))),
    };
    Ok(ExternalResidual {
        path,
        factors,
        alpha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moss_image_training::{target_paths, PROJECTIONS};

    fn shapes() -> BTreeMap<String, (usize, usize)> {
        target_paths(42, &[])
            .unwrap()
            .into_iter()
            .map(|path| {
                let shape = match path.rsplit('.').next().unwrap() {
                    "ffn_up_gate" => (16384, 3072),
                    "ffn_down" => (3072, 8192),
                    _ => (3072, 3072),
                };
                (path, shape)
            })
            .chain([
                ("time_embedding.0".to_owned(), (3072, 256)),
                ("time_embedding.2".to_owned(), (3072, 3072)),
                ("shared_block_modulation".to_owned(), (18432, 3072)),
                ("video_head_modulation".to_owned(), (6144, 3072)),
                ("final_linear_video".to_owned(), (128, 3072)),
            ])
            .collect()
    }
    fn tensors(entries: &[(&str, &[usize])]) -> Vec<(String, Vec<usize>)> {
        entries
            .iter()
            .map(|(name, shape)| ((*name).to_owned(), shape.to_vec()))
            .collect()
    }
    fn plan(entries: &[(&str, &[usize])]) -> Result<Vec<ExternalResidual>> {
        external_adapter_plan(&tensors(entries), &shapes())
    }

    /// Key spellings copied from published files; every one names the same projection.
    #[test]
    fn published_key_spellings_reach_the_same_projection() {
        for (down, up, alpha) in [
            // malcolmrey/moss-serenity extracted LoRAs
            (
                "diffusion_model.layers.7.proj.ffn_down.lora_A.weight",
                "diffusion_model.layers.7.proj.ffn_down.lora_B.weight",
                "diffusion_model.layers.7.proj.ffn_down.alpha",
            ),
            // lodestones/MOSS-Image-Base-8-steps-dmd
            (
                "diffusion_model.layers.7.proj.ffn_down.lora_down.weight",
                "diffusion_model.layers.7.proj.ffn_down.lora_up.weight",
                "diffusion_model.layers.7.proj.ffn_down.alpha",
            ),
            // malcolmrey/moss
            (
                "lora_unet_layers_7_proj_ffn_down.lora_down.weight",
                "lora_unet_layers_7_proj_ffn_down.lora_up.weight",
                "lora_unet_layers_7_proj_ffn_down.alpha",
            ),
            // axiomofmind diffusers checkpoints
            (
                "transformer.layers.7.proj.ffn_down.lora_A.weight",
                "transformer.layers.7.proj.ffn_down.lora_B.weight",
                "transformer.layers.7.proj.ffn_down.alpha",
            ),
            // data-archetype/moss_image_base_dmd2, transformer_v2
            (
                "base_model.model.layers.7.proj.ffn_down.lora_A.weight",
                "base_model.model.layers.7.proj.ffn_down.lora_B.weight",
                "base_model.model.layers.7.proj.ffn_down.alpha",
            ),
        ] {
            let plan = plan(&[(down, &[16, 8192]), (up, &[3072, 16]), (alpha, &[])]).unwrap();
            assert_eq!(
                plan,
                [ExternalResidual {
                    path: "layers.7.proj.ffn_down".into(),
                    factors: ExternalFactors::Lora {
                        down: down.into(),
                        up: up.into(),
                        up_rows: None,
                        rank: 16,
                    },
                    alpha: Some(alpha.into()),
                }],
                "{down}"
            );
        }
    }

    /// kohya writes `.` as `_`, so no two module paths may collide once flattened.
    #[test]
    fn flattened_paths_stay_distinct() {
        let shapes = shapes();
        let flat: BTreeSet<String> = shapes.keys().map(|path| path.replace('.', "_")).collect();
        assert_eq!(flat.len(), shapes.len());
        let found = module_path(
            "lora_unet_layers_12_proj_q",
            &shapes.keys().cloned().collect(),
        );
        assert_eq!(found.as_deref(), Some("layers.12.proj.q"));
    }

    #[test]
    fn fused_lora_shares_the_down_matrix_and_splits_the_up_rows() {
        let plan = plan(&[
            (
                "diffusion_model.layers.0.proj.qkv.lora_down.weight",
                &[768, 3072],
            ),
            (
                "diffusion_model.layers.0.proj.qkv.lora_up.weight",
                &[9216, 768],
            ),
            ("diffusion_model.layers.0.proj.qkv.alpha", &[]),
        ])
        .unwrap();
        assert_eq!(plan.len(), 3);
        for (index, (part, target)) in ["q", "k", "v"].into_iter().zip(&plan).enumerate() {
            assert_eq!(target.path, format!("layers.0.proj.{part}"));
            let ExternalFactors::Lora { up_rows, rank, .. } = &target.factors else {
                panic!("expected LoRA")
            };
            assert_eq!((*up_rows, *rank), (Some((index * 3072, 3072)), 768));
            assert_eq!(target.scale(Some(768.), None).unwrap(), 1.);
        }
    }

    /// The ai-toolkit LoKr layout of pmczip and GRTSTUDIO: an 8x8 first factor over a fused
    /// projection, so no projection boundary falls on a block boundary.
    #[test]
    fn fused_lokr_covers_each_projection_once_and_ignores_placeholder_alphas() {
        let plan = plan(&[
            ("diffusion_model.layers.0.proj.qkv.lokr_w1", &[8, 8]),
            ("diffusion_model.layers.0.proj.qkv.lokr_w2", &[1152, 384]),
            ("diffusion_model.layers.0.proj.qkv.alpha", &[]),
            ("diffusion_model.layers.0.proj.q.alpha", &[]),
            ("diffusion_model.layers.0.proj.k.alpha", &[]),
            ("diffusion_model.layers.0.proj.v.alpha", &[]),
        ])
        .unwrap();
        let spans: Vec<_> = plan
            .iter()
            .map(|target| match &target.factors {
                ExternalFactors::Lokr {
                    first_rows,
                    output_rows,
                    inner,
                    ..
                } => (first_rows.unwrap(), output_rows.unwrap(), *inner),
                ExternalFactors::Lora { .. } => panic!("expected LoKr"),
            })
            .collect();
        assert_eq!(
            spans,
            [
                ((0, 3), (0, 3072), None),
                ((2, 4), (768, 3072), None),
                ((5, 3), (384, 3072), None),
            ]
        );
        for (index, ((first, count), (offset, rows), _)) in spans.iter().enumerate() {
            assert_eq!(first * 1152 + offset, index * 3072);
            assert!(offset + rows <= count * 1152);
        }
        assert_eq!(plan[0].scale(Some(9_999_220_736.), None).unwrap(), 1.);
    }

    #[test]
    fn decomposed_lokr_scales_by_its_inner_rank() {
        let plan = plan(&[
            ("diffusion_model.layers.0.proj.o.lokr_w1", &[4, 4]),
            ("diffusion_model.layers.0.proj.o.lokr_w2_a", &[768, 16]),
            ("diffusion_model.layers.0.proj.o.lokr_w2_b", &[16, 768]),
        ])
        .unwrap();
        assert_eq!(plan[0].scale(Some(8.), None).unwrap(), 0.5);
        assert_eq!(plan[0].scale(None, Some(4.)).unwrap(), 0.25);
        assert_eq!(plan[0].scale(None, None).unwrap(), 1.);
    }

    #[test]
    fn trunk_modules_are_targets() {
        let plan = plan(&[
            (
                "diffusion_model.time_embedding.0.lora_down.weight",
                &[8, 256],
            ),
            (
                "diffusion_model.time_embedding.0.lora_up.weight",
                &[3072, 8],
            ),
            (
                "diffusion_model.final_linear_video.lora_A.weight",
                &[8, 3072],
            ),
            (
                "diffusion_model.final_linear_video.lora_B.weight",
                &[128, 8],
            ),
            (
                "lora_unet_shared_block_modulation.lora_down.weight",
                &[8, 3072],
            ),
            (
                "lora_unet_shared_block_modulation.lora_up.weight",
                &[18432, 8],
            ),
        ])
        .unwrap();
        assert_eq!(
            plan.iter().map(|t| t.path.as_str()).collect::<Vec<_>>(),
            [
                "final_linear_video",
                "shared_block_modulation",
                "time_embedding.0"
            ]
        );
    }

    #[test]
    fn nothing_is_dropped_silently() {
        const A: &str = "diffusion_model.layers.0.proj.q.lora_A.weight";
        const B: &str = "diffusion_model.layers.0.proj.q.lora_B.weight";
        let q: [(&str, &[usize]); 2] = [(A, &[2, 3072]), (B, &[3072, 2])];
        assert!(plan(&q).is_ok());
        for (extra, needle) in [
            (
                ("diffusion_model.layers.0.proj.q.dora_scale", &[3072, 1][..]),
                "DoRA",
            ),
            (
                ("layers.0.proj.q.lora_down.weight", &[2, 3072][..]),
                "name the same factor",
            ),
            (
                ("diffusion_model.text_encoder.q.lora_A.weight", &[2, 16][..]),
                "unknown transformer projection",
            ),
            (
                (
                    "diffusion_model.layers.42.proj.q.lora_A.weight",
                    &[2, 16][..],
                ),
                "unknown transformer projection",
            ),
            (
                ("diffusion_model.layers.0.proj.q.hada_w1_a", &[2, 2][..]),
                "unknown tensor",
            ),
            (
                ("diffusion_model.layers.1.proj.q.alpha", &[][..]),
                "an alpha but no weights",
            ),
            (
                ("diffusion_model.layers.0.proj.q.lokr_w1", &[2, 2][..]),
                "mixes LoRA and LoKr",
            ),
        ] {
            let error = plan(&[q[0], q[1], extra]).unwrap_err().to_string();
            assert!(error.contains(needle), "{}: {error}", extra.0);
        }
        for (entries, needle) in [
            (vec![q[0]], "only one of its two"),
            (vec![], "no tensors"),
            (vec![(A, &[2, 4096][..]), q[1]], "do not fit"),
            (
                vec![
                    q[0],
                    q[1],
                    ("layers.0.proj.qkv.lora_A.weight", &[2, 3072][..]),
                    ("layers.0.proj.qkv.lora_B.weight", &[9216, 2][..]),
                ],
                "both on its own and through a fused qkv",
            ),
        ] {
            let error = plan(&entries).unwrap_err().to_string();
            assert!(error.contains(needle), "{needle}: {error}");
        }
        assert_eq!(PROJECTIONS.len() * 42 + 5, shapes().len());
    }
}
