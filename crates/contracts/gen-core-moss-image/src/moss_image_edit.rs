//! Frozen MOSS edit adapter and tensor-neutral execution inputs.
pub use gen_core::moss_image_edit::reference_dimensions;
pub use gen_core::moss_image_edit::{
    MossImageEditExecutionReport, MossImageEditInputs, MossImageEditReferenceReceipt,
    EDIT_COMPONENT, EDIT_CONFIG_SHA256, EDIT_CONTRACT, EDIT_REPOSITORY, EDIT_REVISION,
    EDIT_WEIGHTS_LICENSE, EDIT_WEIGHTS_SHA256,
};
use gen_core::{Error, GenerationRequest, Image, Result};
use std::collections::BTreeMap;

/// Request-local reference residency plus the largest sequential encoder workspace.
/// Both native encoders finish a logical F32 latent readback before the next image;
/// all original RGB slots, packed latents and layer K/V remain accounted concurrently.
/// No request-local allocation is eligible for a warm resident-weight credit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MossEditReferenceMemory {
    pub tokens: u64,
    pub persistent_bytes: u64,
    pub encoder_bytes: u64,
}
impl MossEditReferenceMemory {
    pub fn checked(inputs: MossImageEditInputs<'_>) -> Result<Self> {
        let overflow = || Error::Unsupported("MOSS edit reference memory overflow".into());
        let mut result = Self {
            tokens: 0,
            persistent_bytes: 0,
            encoder_bytes: 0,
        };
        for ([width, height], original) in inputs.validate()?.into_iter().zip(inputs.references) {
            let pixels = u64::from(width)
                .checked_mul(u64::from(height))
                .ok_or_else(overflow)?;
            let tokens = pixels / 256;
            result.tokens = result.tokens.checked_add(tokens).ok_or_else(overflow)?;
            // Packed F32 reference latents plus all cached BF16 K/V, or one live
            // layer pair when uncached. No cross-request cache receives a warm credit.
            let kv_layers = if inputs.use_kv_cache { 42 } else { 1 };
            result.persistent_bytes = tokens
                .checked_mul(128 * 4 + 3072 * 2 * 2 * kv_layers)
                .and_then(|n| n.checked_add(original.pixels.len() as u64))
                .and_then(|n| n.checked_add(result.persistent_bytes))
                .ok_or_else(overflow)?;
            // Existing full-F32 encoder activation envelope, normalized host/device RGB,
            // resized RGB, packed latent readback, and horizontal Lanczos intermediate.
            // Coefficient storage: at most 6*max(input, output) + 2*output weights per axis, 4 bytes
            // each, plus (start, Vec) metadata for each output coordinate.
            let coefficients = u64::from(original.width.max(width))
                .checked_add(u64::from(original.height.max(height)))
                .and_then(|n| n.checked_mul(6 * 4))
                .and_then(|n| n.checked_add((u64::from(width) + u64::from(height)) * (2 * 4 + 32)))
                .ok_or_else(overflow)?;
            let encoder = pixels
                .checked_mul(384 * 4 * 12 + 3 * 4 * 2 + 3)
                .and_then(|n| n.checked_add(tokens * 128 * 4))
                .and_then(|n| n.checked_add(u64::from(width) * u64::from(original.height) * 3))
                .and_then(|n| n.checked_add(coefficients))
                .ok_or_else(overflow)?;
            result.encoder_bytes = result.encoder_bytes.max(encoder);
        }
        Ok(result)
    }

    /// Full reference-only R*R or body B*(B+R) matrix, whichever is larger.
    /// Batch images and CFG branches execute sequentially; K/V is shared, not tiled.
    pub fn attention_elements(self, body_tokens: u64) -> Result<u64> {
        let references = self.tokens.checked_mul(self.tokens);
        let body = body_tokens
            .checked_add(self.tokens)
            .and_then(|n| n.checked_mul(body_tokens));
        references
            .zip(body)
            .map(|(r, b)| r.max(b))
            .ok_or_else(|| Error::Unsupported("MOSS edit attention memory overflow".into()))
    }
}
/// Resolve edit-only defaults without mutating an ordinary request or accepting img2img strength.
pub fn edit_request(request: &GenerationRequest) -> Result<GenerationRequest> {
    let policy_request = gen_core::moss_image::moss_policy_request(request);
    let edited = gen_core_moss_image_policy::apply_edit_defaults(&policy_request)
        .map_err(|error| Error::Unsupported(error.message().into()))?;
    let mut request = request.clone();
    let ext = request
        .extensions
        .moss_image
        .get_or_insert_with(gen_core::MossImageExtension::default);
    ext.options = edited.moss_image.map(Into::into);
    request.steps = edited.steps;
    request.guidance = edited.guidance;
    request.scheduler_shift = edited.scheduler_shift;
    Ok(request)
}

/// Packed reference rows one MOSS edit forward attends beside the target, on either backend: every
/// slot at its no-crop resize from [`MossImageEditInputs::validate`], one row per 16-pixel square
/// (8x VAE downsample, then the 2x2 latent pack). With or without the K/V cache, the guided
/// attention reads all of them as one shared span.
pub fn edit_reference_rows(inputs: MossImageEditInputs<'_>) -> Result<u64> {
    inputs
        .validate()?
        .into_iter()
        .try_fold(0u64, |rows, [width, height]| {
            (u64::from(width) / 16)
                .checked_mul(u64::from(height) / 16)
                .and_then(|n| rows.checked_add(n))
                .ok_or_else(|| Error::Unsupported("MOSS edit reference rows overflow".into()))
        })
}

/// Extra live bytes an active NAG request adds above a MOSS route's NAG-off peak, on either
/// backend. `Ok(None)` without active NAG (absent, `phi` 0 or `alpha` 0), before any other work.
///
/// A text-to-image request prices the shared default unchanged. An edit carries its references in
/// `extensions.moss_image.edit`, not in `conditioning`, so the shared default would price no
/// reference rows while the guided attention reads them all as a shared span: the edit prices
/// [`edit_reference_rows`] instead. It is priced on the request the provider renders
/// ([`edit_request`]), whose captions (the positive prompt or supplied embeddings, and the NAG
/// negative) are text only and truncated to its resolved `max_sequence_length`.
pub fn request_nag_workspace_bytes(
    variant: gen_core::moss_image::MossImageVariant,
    capabilities: &gen_core::Capabilities,
    req: &GenerationRequest,
) -> Result<Option<u64>> {
    if req.active_nag().is_none() {
        return Ok(None);
    }
    let Some(edit) = req
        .extensions
        .moss_image
        .as_ref()
        .and_then(|ext| ext.edit.as_ref())
    else {
        return gen_core::nag_request_workspace_bytes(
            capabilities,
            req,
            gen_core::NagRequestShape::of(req),
        );
    };
    let reference_rows = edit_reference_rows(edit.as_inputs())?;
    let normalized = edit_request(req)?;
    let caption_rows = u64::from(
        gen_core::moss_image::MossImageResolved::resolve(variant, &normalized)?.max_sequence_length,
    );
    gen_core::nag_request_workspace_bytes(
        capabilities,
        &normalized,
        gen_core::NagRequestShape::of(&normalized)
            .with_reference_tokens(reference_rows)
            .with_positive_tokens(caption_rows)
            .with_negative_tokens(caption_rows),
    )
}
pub fn edit_adapter_shapes() -> BTreeMap<String, Vec<usize>> {
    let mut shapes = BTreeMap::new();
    for layer in 0..42 {
        for (projection, input, output) in [
            ("q", 3072, 3072),
            ("k", 3072, 3072),
            ("v", 3072, 3072),
            ("o", 3072, 3072),
            ("ffn_up_gate", 3072, 16384),
            ("ffn_down", 8192, 3072),
        ] {
            shapes.insert(
                format!("layers.{layer}.proj.{projection}.lora_A"),
                vec![64, input],
            );
            shapes.insert(
                format!("layers.{layer}.proj.{projection}.lora_B"),
                vec![output, 64],
            );
        }
    }
    shapes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moss_image::MossImageAcceleration;
    #[test]
    fn ordered_slots_and_aggregate_reference_memory() {
        let image = |width, height, value| Image {
            width,
            height,
            pixels: vec![value; (width * height * 3) as usize],
        };
        // 4, 3, 3, 3 tokens: mixed aspect ratios, with the last slot an exact repeat.
        let references = [
            image(32, 32, 1),
            image(16, 48, 2),
            image(48, 16, 3),
            image(16, 48, 2),
        ];
        let mut previous = 0;
        for (count, tokens, persistent, reference_square) in [
            (1, 4, 2_069_504, 16),
            (2, 7, 3_621_632, 49),
            (3, 10, 5_173_760, 100),
            (4, 13, 6_725_888, 169),
        ] {
            let inputs = MossImageEditInputs {
                references: &references[..count],
                ..Default::default()
            };
            assert_eq!(
                inputs.validate().unwrap(),
                references[..count]
                    .iter()
                    .map(|r| [r.width, r.height])
                    .collect::<Vec<_>>()
            );
            let memory = MossEditReferenceMemory::checked(inputs).unwrap();
            assert_eq!(memory.tokens, tokens);
            // Independent arithmetic: each token owns 512 latent bytes, 516096 KV
            // bytes, and 768 source RGB bytes. No unique-image or max-image reduction.
            assert_eq!(memory.persistent_bytes, persistent);
            assert!(memory.persistent_bytes > previous);
            previous = memory.persistent_bytes;
            assert_eq!(memory.encoder_bytes, 18_911_232);
            assert_eq!(memory.attention_elements(2).unwrap(), reference_square);
            assert_eq!(memory.attention_elements(20).unwrap(), 20 * (20 + tokens));
            assert!(memory.attention_elements(u64::MAX).is_err());
        }
        let uncached = MossEditReferenceMemory::checked(MossImageEditInputs {
            references: &references,
            use_kv_cache: false,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(uncached.tokens, 13);
        assert_eq!(
            uncached.persistent_bytes, 176_384,
            "all F32 latents/RGB plus one live KV pair"
        );
        assert_eq!(uncached.encoder_bytes, 18_911_232);
        for references in [vec![], vec![references[0].clone(); 5]] {
            assert!(MossImageEditInputs {
                references: &references,
                ..Default::default()
            }
            .validate()
            .is_err());
        }
        let mut reversed = references.to_vec();
        reversed.reverse();
        assert_eq!(
            MossImageEditInputs {
                references: &reversed,
                ..Default::default()
            }
            .validate()
            .unwrap(),
            [[16, 48], [48, 16], [16, 48], [32, 32]]
        );
        let invalid = [Image {
            width: u32::MAX,
            height: u32::MAX,
            pixels: vec![],
        }];
        assert!(MossImageEditInputs {
            references: &invalid,
            ..Default::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn edit_contract_rejects_combination_and_preserves_controls() {
        let r = GenerationRequest {
            seed: Some(13),
            width: 640,
            height: 384,
            ..Default::default()
        };
        let edit = edit_request(&r).unwrap();
        assert_eq!(
            (
                edit.steps,
                edit.guidance,
                edit.seed,
                edit.width,
                edit.height
            ),
            (Some(30), Some(4.0), Some(13), 640, 384)
        );
        assert_eq!(
            edit.extensions
                .moss_image
                .unwrap()
                .options
                .unwrap()
                .uncond_skip_layers,
            Some(vec![])
        );
        assert!(r.extensions.moss_image.is_none());
        let mut invalid = r;
        invalid.extensions.moss_image = Some(gen_core::MossImageExtension::from_options(
            crate::moss_image::MossImageOptions {
                acceleration: MossImageAcceleration::Dmd(Default::default()),
                ..Default::default()
            },
        ));
        assert!(edit_request(&invalid).is_err());
        assert_eq!(reference_dimensions(999, 333, 512).unwrap(), [512, 176]);
        assert_eq!(reference_dimensions(8, 40, 512).unwrap(), [16, 48]);
        assert!(reference_dimensions(100, 100, 0).is_err());
        assert_eq!(edit_adapter_shapes().len(), 504);
        assert_eq!(
            edit_adapter_shapes()["layers.41.proj.ffn_down.lora_A"],
            [64, 8192]
        );
    }
}

#[cfg(test)]
mod nag_workspace_tests {
    use super::*;
    use crate::moss_image::{
        moss_image_nag_capability, MossImageVariant, MOSS_IMAGE_NAG_WORKSPACE,
    };
    use gen_core::{Capabilities, MossImageExtension, NagConfig, NagRequestShape};

    fn capabilities() -> Capabilities {
        Capabilities {
            nag: Some(moss_image_nag_capability()),
            ..Capabilities::default()
        }
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn image(side: u32) -> Image {
        Image {
            width: side,
            height: side,
            pixels: vec![0; (side * side * 3) as usize],
        }
    }

    /// A 1024² NAG request (CFG off) with `references` edited at `reference_max_edge`.
    fn edit(
        references: Vec<Image>,
        reference_max_edge: u32,
        nag: Option<NagConfig>,
    ) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "make it night".into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = nag;
        req.extensions.moss_image = Some(MossImageExtension::from_edit(
            gen_core::moss_image_edit::MossImageEditRequest {
                references,
                reference_max_edge,
                ..Default::default()
            },
        ));
        req
    }

    fn price(req: &GenerationRequest) -> Option<u64> {
        request_nag_workspace_bytes(MossImageVariant::Sft, &capabilities(), req).unwrap()
    }

    #[test]
    fn four_references_at_edge_2048_price_65536_shared_reference_rows() {
        let req = edit(vec![image(2048); 4], 2048, Some(active()));
        let ext = req.extensions.moss_image.as_ref().unwrap();
        let rows = edit_reference_rows(ext.edit.as_ref().unwrap().as_inputs()).unwrap();
        assert_eq!(rows, 65_536);
        let bytes = price(&req).unwrap();
        assert_eq!(
            bytes,
            MOSS_IMAGE_NAG_WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 65_536)
        );
        // The shared default reads no reference from `conditioning` and under-prices the edit.
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert_eq!(
            default,
            MOSS_IMAGE_NAG_WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 0)
        );
        assert!(bytes > default);
        // `count` multiplies the price.
        let mut batch = req.clone();
        batch.count = 2;
        assert_eq!(price(&batch), Some(2 * bytes));
    }

    #[test]
    fn the_default_edge_512_resizes_each_reference_before_pricing() {
        let req = edit(vec![image(2048); 4], 512, Some(active()));
        let ext = req.extensions.moss_image.as_ref().unwrap();
        assert_eq!(ext.edit.as_ref().unwrap().reference_max_edge, 512);
        // 4 x (512/16)^2.
        assert_eq!(
            edit_reference_rows(ext.edit.as_ref().unwrap().as_inputs()).unwrap(),
            4_096
        );
        assert_eq!(
            price(&req),
            Some(
                MOSS_IMAGE_NAG_WORKSPACE
                    .incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 4_096)
            )
        );
        // A reference smaller than the edge is never upscaled.
        let small = edit(vec![image(256)], 512, Some(active()));
        assert_eq!(
            price(&small),
            Some(
                MOSS_IMAGE_NAG_WORKSPACE
                    .incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 256)
            )
        );
    }

    #[test]
    fn captions_are_priced_at_the_resolved_sequence_cap() {
        let mut req = edit(vec![image(512)], 512, Some(active()));
        req.extensions.moss_image.as_mut().unwrap().options =
            Some(crate::moss_image::MossImageOptions {
                max_sequence_length: 256,
                ..Default::default()
            });
        assert_eq!(
            price(&req),
            Some(
                MOSS_IMAGE_NAG_WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, 256, 256, 1024)
            )
        );
    }

    #[test]
    fn inactive_nag_prices_nothing_before_any_other_work() {
        for nag in [
            None,
            Some(NagConfig {
                phi: 0.0,
                ..active()
            }),
            Some(NagConfig {
                alpha: 0.0,
                ..active()
            }),
        ] {
            // An edit with no reference slot would be refused if anything were validated.
            assert_eq!(price(&edit(vec![], 512, nag.clone())), None);
            assert_eq!(price(&edit(vec![image(2048); 4], 2048, nag)), None);
        }
        // CFG on is refused like the render refuses it (the edit default is guidance 4).
        let mut cfg_on = edit(vec![image(512)], 512, Some(active()));
        cfg_on.guidance = None;
        assert!(
            request_nag_workspace_bytes(MossImageVariant::Sft, &capabilities(), &cfg_on).is_err()
        );
    }

    #[test]
    fn a_text_to_image_request_keeps_the_shared_default() {
        let mut req = GenerationRequest {
            prompt: "a fox".into(),
            width: 1024,
            height: 768,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = Some(active());
        let default =
            gen_core::nag_request_workspace_bytes(&capabilities(), &req, NagRequestShape::of(&req))
                .unwrap();
        assert!(default.is_some());
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            assert_eq!(
                request_nag_workspace_bytes(variant, &capabilities(), &req).unwrap(),
                default
            );
        }
    }
}

/// Pillow-compatible 8-bit RGB separable Lanczos resampling. Intermediate pixels and signed
/// coefficients use Pillow's 22-bit fixed-point rounding, including the horizontal uint8 pass.
pub fn resize_reference(image: &Image, max_edge: u32) -> Result<Image> {
    let [width, height] = reference_dimensions(image.width, image.height, max_edge)?;
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(3));
    if expected != Some(image.pixels.len()) {
        return Err(Error::Unsupported("invalid reference RGB length".into()));
    }
    fn coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
        let scale = input as f64 / output as f64;
        let filter_scale = scale.max(1.0);
        let support = 3.0 * filter_scale;
        let sinc = |v: f64| {
            if v == 0.0 {
                1.0
            } else {
                let p = v * std::f64::consts::PI;
                p.sin() / p
            }
        };
        (0..output)
            .map(|i| {
                let center = (i as f64 + 0.5) * scale;
                let start = ((center - support + 0.5) as isize).max(0) as usize;
                let end = ((center + support + 0.5) as usize).min(input);
                let weights: Vec<f64> = (start..end)
                    .map(|x| {
                        let v = (x as f64 - center + 0.5) / filter_scale;
                        if (-3.0..3.0).contains(&v) {
                            sinc(v) * sinc(v / 3.0)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let sum: f64 = weights.iter().sum();
                (
                    start,
                    weights
                        .into_iter()
                        .map(|w| {
                            let v = w / sum * (1 << 22) as f64;
                            (v + if v < 0.0 { -0.5 } else { 0.5 }) as i32
                        })
                        .collect(),
                )
            })
            .collect()
    }
    let horizontal = coefficients(image.width as usize, width as usize);
    let vertical = coefficients(image.height as usize, height as usize);
    let clip = |sum: i64| ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8;
    let mut intermediate = vec![0u8; width as usize * image.height as usize * 3];
    for y in 0..image.height as usize {
        for (x, (start, weights)) in horizontal.iter().enumerate() {
            for c in 0..3 {
                let sum = weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        image.pixels[(y * image.width as usize + start + i) * 3 + c] as i64
                            * *w as i64
                    })
                    .sum();
                intermediate[(y * width as usize + x) * 3 + c] = clip(sum);
            }
        }
    }
    let mut pixels = vec![0u8; width as usize * height as usize * 3];
    for (y, (start, weights)) in vertical.iter().enumerate() {
        for x in 0..width as usize {
            for c in 0..3 {
                let sum = weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        intermediate[((start + i) * width as usize + x) * 3 + c] as i64 * *w as i64
                    })
                    .sum();
                pixels[(y * width as usize + x) * 3 + c] = clip(sum);
            }
        }
    }
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod resize_tests {
    use super::*;
    #[test]
    fn pillow_frozen_rgb_resize_matches_every_byte() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/tiny_edit/resize_fixture.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let number = |k: &str| case[k].as_u64().unwrap() as u32;
            let bytes = |k: &str| {
                case[k]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u8)
                    .collect::<Vec<_>>()
            };
            let original = Image {
                width: number("width"),
                height: number("height"),
                pixels: bytes("input_rgb"),
            };
            let resized = resize_reference(&original, number("max_edge")).unwrap();
            assert_eq!(
                (resized.width, resized.height),
                (number("output_width"), number("output_height"))
            );
            assert_eq!(
                resized.pixels,
                bytes("expected_rgb"),
                "{}x{} edge{}",
                original.width,
                original.height,
                number("max_edge")
            );
        }
    }
}

/// Validate the complete frozen A/B layout before any backend tensor allocation.
pub fn validate_edit_adapter_headers(
    headers: &[gen_core::weightsmeta::SafetensorsTensorHeader],
) -> Result<()> {
    let expected = edit_adapter_shapes();
    let mut seen = std::collections::BTreeSet::new();
    for header in headers {
        if !seen.insert(header.name.clone())
            || expected.get(&header.name) != Some(&header.shape)
            || header.dtype != gen_core::weightsmeta::Dtype::BF16
            || header.data_bytes != header.shape.iter().map(|n| *n as u64).product::<u64>() * 2
        {
            return Err(Error::Unsupported(format!(
                "invalid MOSS edit tensor: {}",
                header.name
            )));
        }
    }
    if seen.len() != expected.len() {
        return Err(Error::Unsupported(
            "MOSS edit requires all 252 complete rank64 A/B projection pairs".into(),
        ));
    }
    Ok(())
}
/// Complete config identity/semantics, including the exact module and target sets.
pub fn validate_edit_config(value: &serde_json::Value) -> Result<()> {
    use serde_json::json;
    let modules = value["modules"]
        .as_object()
        .ok_or_else(|| Error::Unsupported("missing MOSS edit modules".into()))?;
    let targets = value["targets"]
        .as_array()
        .ok_or_else(|| Error::Unsupported("missing MOSS edit targets".into()))?;
    let shapes = edit_adapter_shapes();
    let expected: std::collections::BTreeSet<_> = shapes
        .keys()
        .filter_map(|k| k.strip_suffix(".lora_A").map(str::to_string))
        .collect();
    let target_set: std::collections::BTreeSet<_> = targets
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    if value["format"] != "moss-edit-lora"
        || value["format_version"] != 1
        || value["metadata"]["edit_contract"] != EDIT_CONTRACT
        || value["weights_sha256"] != EDIT_WEIGHTS_SHA256
        || modules
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            != expected
        || target_set != expected
        || targets.len() != 252
        || value["metadata"]["model_config"]
            != json!({"dim":3072,"ffn_dim":8192,"freq_dim":256,"latent_channels":128,"num_heads":24,"num_layers":42,"rope_base":10000.0,"text_dim":4096})
    {
        return Err(Error::Unsupported(
            "invalid frozen MOSS edit configuration".into(),
        ));
    }
    for name in expected {
        let module = &modules[&name];
        if module["rank"] != 64
            || module["alpha"] != 64.0
            || module["dropout"] != 0.0
            || module["param_dtype"] != "bfloat16"
            || module["in_features"] != shapes[&format!("{name}.lora_A")][1]
            || module["out_features"] != shapes[&format!("{name}.lora_B")][0]
        {
            return Err(Error::Unsupported(format!(
                "invalid MOSS edit module configuration: {name}"
            )));
        }
    }
    Ok(())
}
#[cfg(test)]
mod package_tests {
    use super::*;
    use gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};
    #[test]
    fn frozen_package_config_and_all_504_headers_are_exact() {
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/tiny_edit/adapter_config.json"
        ))
        .unwrap();
        validate_edit_config(&config).unwrap();
        for change in [
            "rank",
            "alpha",
            "dropout",
            "param_dtype",
            "in_features",
            "out_features",
        ] {
            let mut corrupt = config.clone();
            corrupt["modules"]["layers.0.proj.q"][change] = serde_json::json!(-1);
            assert!(validate_edit_config(&corrupt).is_err(), "{change}");
        }
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../gen-core/tests/fixtures/moss_image/tiny_edit/adapter_header.json"
        ))
        .unwrap();
        let headers: Vec<_> = fixture
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.as_str() != "__metadata__")
            .map(|(name, value)| SafetensorsTensorHeader {
                name: name.clone(),
                dtype: if value["dtype"] == "BF16" {
                    Dtype::BF16
                } else {
                    Dtype::F32
                },
                shape: value["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect(),
                data_bytes: value["data_offsets"][1].as_u64().unwrap()
                    - value["data_offsets"][0].as_u64().unwrap(),
            })
            .collect();
        validate_edit_adapter_headers(&headers).unwrap();
        let mut missing = headers.clone();
        missing.pop();
        assert!(validate_edit_adapter_headers(&missing).is_err());
        let mut duplicate = headers.clone();
        duplicate[1] = duplicate[0].clone();
        assert!(validate_edit_adapter_headers(&duplicate).is_err());
        let mut wrong_dtype = headers.clone();
        wrong_dtype[0].dtype = Dtype::F32;
        assert!(validate_edit_adapter_headers(&wrong_dtype).is_err());
        let mut wrong_shape = headers;
        wrong_shape[0].shape[0] += 1;
        assert!(validate_edit_adapter_headers(&wrong_shape).is_err());
    }
}
