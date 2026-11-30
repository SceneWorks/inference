//! SDXL CLIP text encoder facade backed by the shared L2
//! [`mlx_gen::towers::clip_text::ClipTextTower`] (`SW-7004`), preserving SDXL's iOS quantum
//! pricing metadata (`ClipPrice`, `text_pack_facts`) and guarded execution hooks.

use mlx_rs::{Array, Dtype};

use mlx_gen::nn::TokenEmbedding;
#[cfg(test)]
use mlx_gen::towers::clip_text::causal_mask;
use mlx_gen::towers::clip_text::{
    ClipActivation as SharedClipActivation, ClipHeadConfig, ClipMaskMode, ClipQuantumHooks,
    ClipTextConfig as SharedClipTextConfig, ClipTextLayer, ClipTextTower, EosPoolStrategy,
};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::config::{ClipActivation, ClipTextConfig};

/// The six actual per-layer Linear names. Constructor routing and header pack projection share
/// this table; token/position embeddings, norms and ordinary biases are not packing targets.
const LAYER_LINEAR_NAMES: [&str; 6] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
];
const TEXT_PROJECTION: &str = "text_projection";

/// `(path, has_dense_bias)` of exactly the actual CLIP quantization walk.
pub(crate) fn quantizable_text_paths(cfg: &ClipTextConfig) -> Vec<(String, bool)> {
    let mut paths = Vec::new();
    for layer in 0..cfg.num_layers {
        for name in LAYER_LINEAR_NAMES {
            paths.push((format!("text_model.encoder.layers.{layer}.{name}"), true));
        }
    }
    if cfg.projection_dim.is_some() {
        paths.push((TEXT_PROJECTION.to_owned(), false));
    }
    paths
}

/// One actual projection-pack point.
pub(crate) struct TextPackPoint {
    pub path: String,
    pub before_resident: u64,
    pub scratch: u64,
}

pub(crate) struct TextPackFacts {
    pub retained: u64,
    pub points: Vec<TextPackPoint>,
    pub failures: Vec<usize>,
}

pub(crate) fn text_pack_facts(
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
    cfg: &ClipTextConfig,
    bits: Option<i32>,
) -> Result<TextPackFacts> {
    let (facts, failure) = text_pack_prefix(headers, cfg, bits)?;
    match failure {
        Some(error) => Err(error),
        None => Ok(facts),
    }
}

pub(crate) fn text_pack_prefix(
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
    cfg: &ClipTextConfig,
    bits: Option<i32>,
) -> Result<(TextPackFacts, Option<Error>)> {
    text_pack_accounting(headers, cfg, bits, true)
}

pub(crate) fn text_pack_accounting(
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
    cfg: &ClipTextConfig,
    bits: Option<i32>,
    stop_at_failure: bool,
) -> Result<(TextPackFacts, Option<Error>)> {
    use mlx_gen::ios_quantum::allocated_bytes;
    let overflow = || Error::Msg("sdxl text pack header byte extent overflow".into());
    let resident = |h: &mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader| -> Result<u64> {
        let source = crate::quant::header_dtype(h.dtype)?;
        let loaded = crate::quant::loaded_header_dtype(headers, h)?;
        let bytes = if source == loaded {
            h.data_bytes
        } else {
            h.materialized_bytes(crate::quantum::dtype_bytes(loaded))
                .map_err(|e| Error::Msg(e.to_string()))?
        };
        Ok(allocated_bytes(bytes))
    };
    let mut retained = 0u64;
    for header in headers {
        retained = retained
            .checked_add(resident(header)?)
            .ok_or_else(overflow)?;
    }
    let Some(bits) = bits else {
        return Ok((
            TextPackFacts {
                retained,
                points: Vec::new(),
                failures: Vec::new(),
            },
            None,
        ));
    };
    let bit_width = u64::try_from(bits)
        .ok()
        .filter(|b| *b != 0)
        .ok_or_else(|| Error::Msg("sdxl text pack requires positive bits".into()))?;
    let mut points = Vec::new();
    let mut first_failure = None;
    let mut failures = Vec::new();
    for (path, has_bias) in quantizable_text_paths(cfg) {
        let linear = clip_header_linear(headers, &path, has_bias)?;
        if linear.bits.is_some() {
            continue;
        }
        let shape = &linear.base.base_shape;
        let weight_name = format!("{path}.weight");
        let weight = headers
            .iter()
            .find(|h| h.name == weight_name)
            .ok_or(Error::MissingTensor(weight_name))?;
        let bias_bytes = if has_bias {
            let name = format!("{path}.bias");
            headers
                .iter()
                .find(|h| h.name == name)
                .ok_or(Error::MissingTensor(name))?
                .materialized_bytes(2)
                .map_err(|e| Error::Msg(e.to_string()))?
        } else {
            0
        };
        let elements = shape.iter().try_fold(1u64, |n, &d| {
            n.checked_mul(u64::try_from(d).map_err(|_| overflow())?)
                .ok_or_else(overflow)
        })?;
        points.push(TextPackPoint {
            path: path.clone(),
            before_resident: retained,
            scratch: crate::quant::quantize_bytes_from_metadata(elements, bias_bytes, bits),
        });
        if shape.len() < 2 {
            let error = Error::Msg("sdxl text pack requires at least two dimensions".into());
            failures.push(points.len() - 1);
            if stop_at_failure {
                return Ok((
                    TextPackFacts {
                        retained,
                        points,
                        failures,
                    },
                    Some(error),
                ));
            }
            first_failure.get_or_insert(error);
            continue;
        }
        let input = u64::try_from(*shape.last().unwrap()).map_err(|_| overflow())?;
        let output = shape[..shape.len() - 1].iter().try_fold(1u64, |n, &d| {
            n.checked_mul(u64::try_from(d).map_err(|_| overflow())?)
                .ok_or_else(overflow)
        })?;
        let group = crate::quant::GROUP_SIZE as u64;
        if input % group != 0 {
            let error = Error::Msg("sdxl text pack input is not group-aligned".into());
            failures.push(points.len() - 1);
            if stop_at_failure {
                return Ok((
                    TextPackFacts {
                        retained,
                        points,
                        failures,
                    },
                    Some(error),
                ));
            }
            first_failure.get_or_insert(error);
            continue;
        }
        let code_row = input
            .checked_mul(bit_width)
            .ok_or_else(overflow)?
            .div_ceil(32)
            .checked_mul(4)
            .ok_or_else(overflow)?;
        let codes = output.checked_mul(code_row).ok_or_else(overflow)?;
        let companion = output
            .checked_mul(input / group)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        retained = retained
            .checked_sub(resident(weight)?)
            .ok_or_else(overflow)?
            .checked_add(allocated_bytes(codes))
            .and_then(|n| n.checked_add(allocated_bytes(companion)))
            .and_then(|n| n.checked_add(allocated_bytes(companion)))
            .ok_or_else(overflow)?;
    }
    Ok((
        TextPackFacts {
            retained,
            points,
            failures,
        },
        first_failure,
    ))
}

/// Complete CLIP pricing component, built from file headers without a native weight/model graph.
pub(crate) struct ClipPrice {
    token_embedding: mlx_gen::adapters::facts::TensorFacts,
    position_embedding: mlx_gen::adapters::facts::TensorFacts,
    layers: Vec<ClipLayerPrice>,
    final_ln_w: mlx_gen::adapters::facts::TensorFacts,
    final_ln_b: mlx_gen::adapters::facts::TensorFacts,
    text_projection: Option<crate::quantum::LinearWork>,
}

fn clip_embeddings_scratch(b: i32, n: i32, dim: i32, dtype: Dtype) -> u64 {
    3 * mlx_gen::ios_quantum::tensor_bytes(
        crate::quantum::dtype_bytes(dtype),
        &[b as u64, n as u64, dim as u64],
    )
}

struct ClipLayerPrice {
    ln1_w: mlx_gen::adapters::facts::TensorFacts,
    norms: [mlx_gen::adapters::facts::TensorFacts; 3],
    projections: [crate::quantum::LinearWork; 6],
    num_heads: i32,
    head_dim: i32,
}

pub(crate) fn clip_header_tensor(
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
    name: &str,
) -> Result<mlx_gen::adapters::facts::TensorFacts> {
    let header = headers
        .iter()
        .find(|h| h.name == name)
        .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let shape = header
        .shape
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| Error::Msg("sdxl CLIP header dimension exceeds native i32".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(mlx_gen::adapters::facts::TensorFacts {
        shape,
        dtype: crate::quant::loaded_header_dtype(headers, header)?,
        strides: Vec::new(),
    })
}

pub(crate) fn clip_header_linear(
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
    base: &str,
    biased: bool,
) -> Result<crate::quantum::LinearWork> {
    use mlx_gen::adapters::LinearFacts;
    let bias = if biased {
        Some(clip_header_tensor(headers, &format!("{base}.bias"))?)
    } else {
        None
    };
    let packed = headers.iter().any(|h| h.name == format!("{base}.scales"));
    let weight = clip_header_tensor(headers, &format!("{base}.weight"))?;
    let (weights, shape, bits) = if packed {
        let scales = clip_header_tensor(headers, &format!("{base}.scales"))?;
        let bits = mlx_gen::quant::packed_bits_from_metadata(
            &weight.shape,
            weight.dtype,
            &scales.shape,
            scales.dtype,
            crate::quant::GROUP_SIZE,
        )?;
        let offsets = clip_header_tensor(headers, &format!("{base}.biases"))?;
        let shape = vec![scales.shape[0], scales.shape[1] * crate::quant::GROUP_SIZE];
        (vec![weight, scales, offsets], shape, Some(bits))
    } else {
        let shape = weight.shape.clone();
        (vec![weight], shape, None)
    };
    Ok(crate::quantum::LinearWork {
        base: LinearFacts {
            base_shape: shape,
            is_quantized: bits.is_some(),
            source_packed: false,
            has_live_adapters: false,
            adapter_count: 0,
            bias_shape: bias.as_ref().map(|b| b.shape.clone()),
        },
        weights,
        bias,
        residuals: Vec::new(),
        group_size: crate::quant::GROUP_SIZE,
        bits,
        native: None,
    })
}

impl ClipLayerPrice {
    fn of(layer: &ClipTextLayer) -> Self {
        Self {
            ln1_w: mlx_gen::adapters::facts::TensorFacts::of(layer.ln1_w()),
            norms: [layer.ln1_b(), layer.ln2_w(), layer.ln2_b()]
                .map(mlx_gen::adapters::facts::TensorFacts::of),
            projections: [
                layer.q(),
                layer.k(),
                layer.v(),
                layer.out(),
                layer.fc1(),
                layer.fc2(),
            ]
            .map(crate::quantum::LinearWork::of),
            num_heads: layer.num_heads(),
            head_dim: layer.head_dim(),
        }
    }

    fn validate(&self, shape: &[i32], mask_tokens: i32) -> Result<Vec<i32>> {
        let width = *shape
            .last()
            .ok_or_else(|| crate::quantum::native_shape_failure("CLIP hidden state is scalar"))?;
        layer_norm_operands(&self.ln1_w, &self.norms[0], width)?;
        let (b, n) = (shape[0], shape[1]);
        let heads = self.num_heads * self.head_dim;
        for projection in &self.projections[..3] {
            let projected = projection.output_shape(shape)?;
            same_elements(&projected, &[b, n, heads])?;
        }
        if !crate::quantum::broadcasts(
            &[b, self.num_heads, n, n],
            &[1, 1, mask_tokens, mask_tokens],
        ) {
            return Err(crate::quantum::native_shape_failure(
                "CLIP causal mask does not broadcast over attention",
            ));
        }
        let attended = self.projections[3].output_shape(&[b, n, heads])?;
        let residual = crate::adapters::broadcast_shape(shape, &attended)?;
        layer_norm_operands(&self.norms[1], &self.norms[2], *residual.last().unwrap())?;
        let hidden = self.projections[4].output_shape(&residual)?;
        let mlp = self.projections[5].output_shape(&hidden)?;
        crate::adapters::broadcast_shape(&residual, &mlp)
    }

    fn output_dtype(&self, x: Dtype) -> Dtype {
        [0, 3, 4, 5].iter().fold(x, |d, &index| {
            Dtype::from_promoting_types(d, self.projections[index].output_dtype(d))
        })
    }

    fn quantum_scratch(&self, b: i32, n: i32, x: Dtype) -> u64 {
        let act = crate::quantum::dtype_bytes(self.output_dtype(x));
        let casts = if act > crate::quantum::dtype_bytes(x) {
            mlx_gen::ios_quantum::tensor_bytes(
                act,
                &[3, b as u64, n as u64, self.ln1_w.shape[0] as u64],
            )
            .saturating_add(crate::quantum::page_slack(3))
        } else {
            0
        };
        casts.saturating_add(crate::quantum::clip_layer_bytes(
            b,
            n,
            self.ln1_w.shape[0] as u64,
            self.projections[4].output_width(),
            self.num_heads,
            self.head_dim,
            true,
            act,
            crate::quantum::backend(),
        ))
    }
}

fn layer_norm_operands(
    weight: &mlx_gen::adapters::facts::TensorFacts,
    bias: &mlx_gen::adapters::facts::TensorFacts,
    width: i32,
) -> Result<()> {
    for operand in [weight, bias] {
        if operand.shape.len() != 1 || operand.shape[0] != width {
            return Err(crate::quantum::native_shape_failure(
                "layer_norm operand does not match the input's last axis",
            ));
        }
    }
    Ok(())
}

pub(crate) fn linear_output(linear: &crate::quantum::LinearWork, width: i32) -> Result<i32> {
    linear
        .output_shape(&[width])?
        .last()
        .copied()
        .ok_or_else(|| crate::quantum::native_shape_failure("linear output is scalar"))
}

fn same_elements(from: &[i32], to: &[i32]) -> Result<()> {
    let elements = |shape: &[i32]| {
        shape
            .iter()
            .fold(1i128, |n, &d| n.saturating_mul(i128::from(d)))
    };
    if elements(from) != elements(to) {
        return Err(crate::quantum::native_shape_failure(
            "CLIP reshape element counts differ",
        ));
    }
    Ok(())
}

fn clip_final_scratch(
    b: i32,
    n: i32,
    dim: i32,
    input: Dtype,
    weight: &mlx_gen::adapters::facts::TensorFacts,
    bias: &mlx_gen::adapters::facts::TensorFacts,
    projection: Option<&crate::quantum::LinearWork>,
) -> u64 {
    use crate::quantum as q;
    let normed =
        Dtype::from_promoting_types(Dtype::from_promoting_types(input, weight.dtype), bias.dtype);
    let row = mlx_gen::ios_quantum::tensor_bytes(q::dtype_bytes(normed), &[b as u64, dim as u64]);
    let projection = projection.map_or(0, |p| {
        p.operand_bytes(&[b, dim], normed)
            + mlx_gen::ios_quantum::tensor_bytes(
                q::dtype_bytes(p.output_dtype(normed)),
                &[b as u64, p.output_width()],
            )
    });
    let pool = row * n as u64 + row + projection;
    let gather = mlx_gen::ios_quantum::allocated_bytes(mlx_gen::ios_quantum::tensor_bytes(
        q::dtype_bytes(Dtype::Int32),
        &[b as u64],
    ));
    gather.saturating_add(
        q::final_norm_bytes_from_metadata(&[b, n, dim], input, weight, bias).max(pool),
    )
}

impl ClipPrice {
    pub(crate) fn from_headers(
        headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
        prefix: &str,
        cfg: &ClipTextConfig,
    ) -> Result<Self> {
        for header in headers {
            crate::quant::header_dtype(header.dtype)?;
        }
        let tensor = |suffix: &str| clip_header_tensor(headers, &format!("{prefix}.{suffix}"));
        let token_embedding = tensor("embeddings.token_embedding.weight")?;
        let position_embedding = tensor("embeddings.position_embedding.weight")?;
        let mut layers = Vec::new();
        for index in 0..cfg.num_layers {
            let layer = format!("{prefix}.encoder.layers.{index}");
            let head_dim = cfg.model_dims / cfg.num_heads;
            let ln1_w = clip_header_tensor(headers, &format!("{layer}.layer_norm1.weight"))?;
            let norms = [
                clip_header_tensor(headers, &format!("{layer}.layer_norm1.bias"))?,
                clip_header_tensor(headers, &format!("{layer}.layer_norm2.weight"))?,
                clip_header_tensor(headers, &format!("{layer}.layer_norm2.bias"))?,
            ];
            let linear = |index| {
                clip_header_linear(
                    headers,
                    &format!("{layer}.{}", LAYER_LINEAR_NAMES[index]),
                    true,
                )
            };
            layers.push(ClipLayerPrice {
                ln1_w,
                norms,
                projections: [
                    linear(0)?,
                    linear(1)?,
                    linear(2)?,
                    linear(3)?,
                    linear(4)?,
                    linear(5)?,
                ],
                num_heads: cfg.num_heads,
                head_dim,
            });
        }
        let final_ln_w = tensor("final_layer_norm.weight")?;
        let final_ln_b = tensor("final_layer_norm.bias")?;
        let text_projection = if cfg.projection_dim.is_some() {
            Some(clip_header_linear(headers, TEXT_PROJECTION, false)?)
        } else {
            None
        };
        Ok(Self {
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection,
        })
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        for layer in &mut self.layers {
            for projection in &mut layer.projections {
                projection.pack(bits)?;
            }
        }
        if let Some(projection) = &mut self.text_projection {
            projection.pack(bits)?;
        }
        Ok(())
    }

    pub(crate) fn pack_witness_terms(&mut self, bits: i32) -> Result<()> {
        let projections = self
            .layers
            .iter_mut()
            .flat_map(|layer| &mut layer.projections)
            .chain(self.text_projection.iter_mut());
        for projection in projections {
            if let Err(error) = projection.pack(bits) {
                if !crate::quantum::is_native_shape_failure(&error) {
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn pooled_width(&self) -> i32 {
        match &self.text_projection {
            Some(projection) => projection.output_width() as i32,
            None => self.token_embedding.shape[1],
        }
    }

    pub(crate) fn price_forward_with_hidden(
        &self,
        b: i32,
        n: i32,
        out: &mut crate::quantum::Quanta,
    ) -> Result<(mlx_gen::adapters::facts::TensorFacts, Dtype)> {
        let (embeddings, entered) = self.embeddings_quantum(b, n);
        out.push((crate::quantum::CLIP_EMBEDDINGS, embeddings));
        let (mut x, mut shape) = entered?;
        let mut hidden_states = Vec::with_capacity(self.layers.len());
        for index in 0..self.layers.len() {
            let (scratch, next) = self.layer_quantum(index, b, n, x, &shape);
            out.push((crate::quantum::CLIP_LAYER, scratch));
            (x, shape) = next?;
            hidden_states.push((x, shape.clone()));
        }
        let (pooled_scratch, pooled) = self.pooled_quantum(b, n, x, &shape);
        out.push((crate::quantum::CLIP_POOLED, pooled_scratch));
        let pooled = pooled?;
        let (dtype, shape) = hidden_states
            .len()
            .checked_sub(2)
            .map_or((x, shape), |i| hidden_states[i].clone());
        Ok((
            mlx_gen::adapters::facts::TensorFacts {
                shape,
                dtype,
                strides: Vec::new(),
            },
            pooled,
        ))
    }

    pub(crate) fn embeddings_quantum(&self, b: i32, n: i32) -> (u64, Result<(Dtype, Vec<i32>)>) {
        let dim = self.token_embedding.shape[1];
        let scratch = clip_embeddings_scratch(b, n, dim, self.token_embedding.dtype);
        if self.position_embedding.shape.len() != 2 || self.position_embedding.shape[1] != dim {
            return (
                scratch,
                Err(crate::quantum::native_shape_failure(
                    "CLIP position embedding does not reshape to the token width",
                )),
            );
        }
        (
            scratch,
            Ok((
                Dtype::from_promoting_types(
                    self.token_embedding.dtype,
                    self.position_embedding.dtype,
                ),
                vec![b, n, dim],
            )),
        )
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn layer_quantum(
        &self,
        index: usize,
        b: i32,
        n: i32,
        x: Dtype,
        shape: &[i32],
    ) -> (u64, Result<(Dtype, Vec<i32>)>) {
        let layer = &self.layers[index];
        let scratch = layer.quantum_scratch(b, n, x);
        (
            scratch,
            layer
                .validate(shape, n)
                .map(|shape| (layer.output_dtype(x), shape)),
        )
    }

    pub(crate) fn pooled_quantum(
        &self,
        b: i32,
        n: i32,
        x: Dtype,
        shape: &[i32],
    ) -> (u64, Result<Dtype>) {
        let dim = self.token_embedding.shape[1];
        let scratch = clip_final_scratch(
            b,
            n,
            dim,
            x,
            &self.final_ln_w,
            &self.final_ln_b,
            self.text_projection.as_ref(),
        );
        let checked =
            layer_norm_operands(&self.final_ln_w, &self.final_ln_b, *shape.last().unwrap())
                .and_then(|()| {
                    same_elements(shape, &[b * n, dim])?;
                    match &self.text_projection {
                        Some(projection) => projection.output_shape(&[b, dim]).map(|_| ()),
                        None => Ok(()),
                    }
                });
        let normed = Dtype::from_promoting_types(
            Dtype::from_promoting_types(x, self.final_ln_w.dtype),
            self.final_ln_b.dtype,
        );
        let pooled = self
            .text_projection
            .as_ref()
            .map_or(normed, |p| p.output_dtype(normed));
        (scratch, checked.map(|()| pooled))
    }

    #[cfg(test)]
    pub(crate) fn projection_facts(&self) -> Vec<(String, crate::quantum::LinearWork)> {
        let mut result = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            for (name, facts) in LAYER_LINEAR_NAMES.iter().zip(&layer.projections) {
                result.push((
                    format!("text_model.encoder.layers.{index}.{name}"),
                    facts.clone(),
                ));
            }
        }
        if let Some(projection) = &self.text_projection {
            result.push((TEXT_PROJECTION.to_owned(), projection.clone()));
        }
        result
    }
}

/// The outputs the SDXL pipeline reads off a CLIP encoder.
pub struct ClipOutput {
    pub last_hidden_state: Array,
    pub hidden_states: Vec<Array>,
    pub pooled: Array,
}

struct SdxlClipQuantum;

impl ClipQuantumHooks for SdxlClipQuantum {
    fn open_scope(&self) -> Result<Option<mlx_gen::ios_quantum::Scope>> {
        Ok(Some(mlx_gen::ios_quantum::Scope::try_new()?))
    }

    fn embeddings_quantum(
        &self,
        b: i32,
        n: i32,
        dim: i32,
        tok_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        Some((
            crate::quantum::CLIP_EMBEDDINGS,
            clip_embeddings_scratch(b, n, dim, tok_dtype),
        ))
    }

    fn layer_quantum(
        &self,
        _layer_idx: usize,
        layer: &ClipTextLayer,
        b: i32,
        n: i32,
        x_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        Some((
            crate::quantum::CLIP_LAYER,
            ClipLayerPrice::of(layer).quantum_scratch(b, n, x_dtype),
        ))
    }

    fn final_quantum(
        &self,
        tower: &ClipTextTower,
        b: i32,
        n: i32,
        x_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        use mlx_gen::adapters::facts::TensorFacts;
        let dim = match tower.token_embedding() {
            TokenEmbedding::Dense(w) => w.shape()[1],
            _ => tower.config().model_dims,
        };
        let scratch = clip_final_scratch(
            b,
            n,
            dim,
            x_dtype,
            &TensorFacts::of(tower.final_ln_w()),
            &TensorFacts::of(tower.final_ln_b()),
            tower
                .text_projection()
                .map(crate::quantum::LinearWork::of)
                .as_ref(),
        );
        Some((crate::quantum::CLIP_POOLED, scratch))
    }

    fn split_layer_attn_mlp(&self) -> bool {
        mlx_gen::ios_quantum::enabled()
    }
}

fn to_shared_config(cfg: &ClipTextConfig) -> SharedClipTextConfig {
    let activation = match cfg.hidden_act {
        ClipActivation::QuickGelu => SharedClipActivation::QuickGelu,
        ClipActivation::Gelu => SharedClipActivation::GeluExact,
    };
    let head = match cfg.projection_dim {
        Some(_) => ClipHeadConfig::EosProjected {
            prefix: TEXT_PROJECTION.to_owned(),
            bias: false,
        },
        None => ClipHeadConfig::None,
    };
    SharedClipTextConfig {
        num_layers: cfg.num_layers as usize,
        model_dims: cfg.model_dims,
        num_heads: cfg.num_heads,
        max_length: cfg.max_length,
        vocab_size: cfg.vocab_size,
        projection_dim: cfg.projection_dim,
        activation,
        layer_norm_eps: 1e-5,
        mask_mode: ClipMaskMode::CausalAdditive,
        eos_pool: EosPoolStrategy::FirstArgmax,
        head,
    }
}

/// A loaded CLIP text encoder backed by [`mlx_gen::towers::clip_text::ClipTextTower`].
pub struct ClipTextEncoder {
    tower: ClipTextTower,
}

/// The actual pair's post-load packing policy, shared by snapshot/LDM loads and raw pricing.
pub(crate) fn quantize_pair(
    te1: &mut ClipTextEncoder,
    te2: &mut ClipTextEncoder,
    bits: i32,
) -> Result<()> {
    let result = crate::quant::guarded_load_quantize(|| {
        mlx_gen::ios_quantum::diagnostic_metadata(
            "sdxl",
            "clip-pack-encoder",
            &[
                ("schema", 1),
                ("encoder", 0),
                ("bits", bits.max(0) as u64),
                ("active", 1),
            ],
        );
        te1.quantize(bits)?;
        mlx_gen::ios_quantum::diagnostic_metadata(
            "sdxl",
            "clip-pack-encoder",
            &[
                ("schema", 1),
                ("encoder", 1),
                ("bits", bits.max(0) as u64),
                ("active", 1),
            ],
        );
        te2.quantize(bits)
    });
    mlx_gen::ios_quantum::diagnostic_metadata(
        "sdxl",
        "clip-pack-encoder",
        &[
            ("schema", 1),
            ("encoder", 1),
            ("bits", bits.max(0) as u64),
            ("active", 0),
            ("completed", u64::from(result.is_ok())),
        ],
    );
    result
}

impl ClipTextEncoder {
    /// Load from a CLIP-text checkpoint (`prefix` = `"text_model"`).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &ClipTextConfig) -> Result<Self> {
        let shared_cfg = to_shared_config(cfg);
        let tower = ClipTextTower::from_weights_with_linear_loader(
            w,
            prefix,
            &shared_cfg,
            crate::quant::GROUP_SIZE,
            crate::quant::lin,
        )?;
        Ok(Self { tower })
    }

    #[cfg(test)]
    pub(crate) fn pooled_width(&self) -> i32 {
        match self.tower.text_projection() {
            Some(p) => crate::quantum::linear_out(p) as i32,
            None => match self.tower.token_embedding() {
                TokenEmbedding::Dense(w) => w.shape()[1],
                _ => self.tower.config().model_dims,
            },
        }
    }

    /// Quantize every Linear (per-layer projections + text projection) to Q4/Q8. Token and
    /// position embeddings stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.tower.quantize_with(
            |layer| {
                mlx_gen::ios_quantum::diagnostic_metadata(
                    "sdxl",
                    "clip-pack-layer",
                    &[("schema", 1), ("layer", layer as u64)],
                );
            },
            |projection, lin| {
                mlx_gen::ios_quantum::diagnostic_metadata(
                    "sdxl",
                    "clip-pack-projection",
                    &[
                        ("schema", 1),
                        ("projection", projection as u64),
                        ("pooled_projection", 0),
                    ],
                );
                crate::quant::quantize_linear(lin, bits)
            },
            |p| {
                mlx_gen::ios_quantum::diagnostic_metadata(
                    "sdxl",
                    "clip-pack-projection",
                    &[("schema", 1), ("projection", 0), ("pooled_projection", 1)],
                );
                crate::quant::quantize_linear(p, bits)
            },
        )
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        self.tower.materialize_weights()
    }

    #[cfg(test)]
    pub(crate) fn payload_layouts_for_test(
        &self,
    ) -> (std::collections::BTreeMap<String, (Vec<i32>, Dtype)>, u64) {
        use mlx_gen::adapters::AdaptableLinear;
        use std::collections::BTreeMap;
        type Layouts = BTreeMap<String, (Vec<i32>, Dtype)>;
        fn record(out: &mut Layouts, bytes: &mut u64, key: String, tensor: &Array) {
            *bytes += mlx_gen::ios_quantum::allocated_bytes(crate::quantum::bytes(tensor));
            out.insert(key, (tensor.shape().to_vec(), tensor.dtype()));
        }
        fn linear(out: &mut Layouts, bytes: &mut u64, key: &str, value: &AdaptableLinear) {
            if let Some((weight, bias)) = value.dense_weight() {
                record(out, bytes, format!("{key}.weight"), weight);
                if let Some(bias) = bias {
                    record(out, bytes, format!("{key}.bias"), bias);
                }
            } else if let Some((codes, scales, offsets, bias, _, _)) = value.quantized_params() {
                for (suffix, tensor) in [("weight", codes), ("scales", scales), ("biases", offsets)]
                {
                    record(out, bytes, format!("{key}.{suffix}"), tensor);
                }
                if let Some(bias) = bias {
                    record(out, bytes, format!("{key}.bias"), bias);
                }
            }
        }
        let (mut out, mut bytes) = (BTreeMap::new(), 0);
        let tok_w = match self.tower.token_embedding() {
            TokenEmbedding::Dense(w) => w,
            _ => panic!("SDXL CLIP token_embedding must stay dense"),
        };
        let pos_w = match self.tower.position_embedding() {
            TokenEmbedding::Dense(w) => w,
            _ => panic!("SDXL CLIP position_embedding must stay dense"),
        };
        for (key, tensor) in [
            ("text_model.embeddings.token_embedding.weight", tok_w),
            ("text_model.embeddings.position_embedding.weight", pos_w),
            (
                "text_model.final_layer_norm.weight",
                self.tower.final_ln_w(),
            ),
            ("text_model.final_layer_norm.bias", self.tower.final_ln_b()),
        ] {
            record(&mut out, &mut bytes, key.into(), tensor);
        }
        for (index, layer) in self.tower.layers().iter().enumerate() {
            let prefix = format!("text_model.encoder.layers.{index}");
            for (key, tensor) in [
                ("layer_norm1.weight", layer.ln1_w()),
                ("layer_norm1.bias", layer.ln1_b()),
                ("layer_norm2.weight", layer.ln2_w()),
                ("layer_norm2.bias", layer.ln2_b()),
            ] {
                record(&mut out, &mut bytes, format!("{prefix}.{key}"), tensor);
            }
            for (name, value) in LAYER_LINEAR_NAMES.iter().zip([
                layer.q(),
                layer.k(),
                layer.v(),
                layer.out(),
                layer.fc1(),
                layer.fc2(),
            ]) {
                linear(&mut out, &mut bytes, &format!("{prefix}.{name}"), value);
            }
        }
        if let Some(projection) = self.tower.text_projection() {
            linear(&mut out, &mut bytes, TEXT_PROJECTION, projection);
        }
        (out, bytes)
    }

    #[cfg(test)]
    pub(crate) fn layer_quantum_for_test(
        &self,
        index: usize,
        x: &Array,
    ) -> (u64, impl Fn() -> Result<Array> + '_) {
        let s = x.shape();
        let layer = &self.tower.layers()[index];
        let scratch = ClipLayerPrice::of(layer).quantum_scratch(s[0], s[1], x.dtype());
        let (n, dtype) = (s[1], x.dtype());
        let x = x.clone();
        (scratch, move || {
            let mask = causal_mask(n, dtype)?;
            layer.forward_with_mask(
                &x,
                mlx_gen::attention::AttnMask::Additive(&mask),
                mlx_gen::ios_quantum::enabled(),
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn price_facts(&self) -> ClipPrice {
        use mlx_gen::adapters::facts::TensorFacts;
        let tok_w = match self.tower.token_embedding() {
            TokenEmbedding::Dense(w) => w,
            _ => panic!("SDXL CLIP token_embedding must stay dense"),
        };
        let pos_w = match self.tower.position_embedding() {
            TokenEmbedding::Dense(w) => w,
            _ => panic!("SDXL CLIP position_embedding must stay dense"),
        };
        ClipPrice {
            token_embedding: TensorFacts::of(tok_w),
            position_embedding: TensorFacts::of(pos_w),
            layers: self.tower.layers().iter().map(ClipLayerPrice::of).collect(),
            final_ln_w: TensorFacts::of(self.tower.final_ln_w()),
            final_ln_b: TensorFacts::of(self.tower.final_ln_b()),
            text_projection: self
                .tower
                .text_projection()
                .map(crate::quantum::LinearWork::of),
        }
    }

    /// Run the encoder over `input_ids` `[B, N]` (int32).
    pub fn forward(&self, input_ids: &Array) -> Result<ClipOutput> {
        let out = self
            .tower
            .forward_with_hooks(input_ids, None, &SdxlClipQuantum)?;
        Ok(ClipOutput {
            last_hidden_state: out.last_hidden_state,
            hidden_states: out.hidden_states,
            pooled: out.pooled,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No native arrays: independently enumerate the F16 CPU fallback live graph and the
    /// eager EOS owner.
    #[test]
    fn final_pool_prices_live_eos_and_native_fallback_scalar_operands() {
        let affine = mlx_gen::adapters::facts::TensorFacts {
            shape: vec![32],
            dtype: Dtype::Float16,
            strides: vec![],
        };
        crate::quantum::with_backend(crate::quantum::Backend::Cpu, || {
            for batch in [1, 2, 5] {
                let elements = batch as u64 * 8 * 32;
                let expected = elements * (3 * 2 + 3 * 4)
                    + 3 * (batch as u64 * 8) * 4
                    + (2 + 1) * 4
                    + batch as u64 * 4;
                assert_eq!(
                    clip_final_scratch(batch, 8, 32, Dtype::Float16, &affine, &affine, None),
                    expected
                );
            }
        });
    }
}

#[cfg(test)]
mod text_pack_rank_tests {
    use super::*;
    use mlx_gen::gen_core::weightsmeta::{Dtype as Stored, SafetensorsTensorHeader as Header};

    fn cfg() -> ClipTextConfig {
        ClipTextConfig {
            num_layers: 0,
            model_dims: 64,
            num_heads: 1,
            max_length: 8,
            vocab_size: 4,
            projection_dim: Some(5),
            hidden_act: ClipActivation::Gelu,
        }
    }
    fn header(name: &str, shape: &[usize], dtype: Stored) -> Header {
        Header {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
            data_bytes: shape.iter().product::<usize>() as u64 * dtype.size() as u64,
        }
    }
    #[test]
    fn dense_text_pack_preserves_all_leading_axes_in_q4_q8_header_bytes_host() {
        for (shape, initial, q4_data, q4_retained, q8_data, q8_retained) in [
            (vec![3, 5, 64], 1920, 2460, 540, 2940, 1020),
            (vec![2, 3, 5, 64], 3840, 4920, 1080, 5880, 2040),
            (vec![1, 64, 64], 8192, 10496, 2304, 12544, 4352),
        ] {
            let headers = [header("text_projection.weight", &shape, Stored::F32)];
            for (bits, data, retained) in [(4, q4_data, q4_retained), (8, q8_data, q8_retained)] {
                let facts = text_pack_facts(&headers, &cfg(), Some(bits)).unwrap();
                assert_eq!(facts.points.len(), 1);
                assert_eq!(facts.points[0].before_resident, initial);
                assert_eq!(
                    facts.points[0].scratch,
                    data + 5 * crate::quantum::PAGE_BYTES
                );
                assert_eq!(facts.retained, retained);
            }
        }
    }
    #[test]
    fn text_pack_rank_generalization_does_not_relax_stored_pack_validator_host() {
        let cfg = cfg();
        let bad_rank = [header("text_projection.weight", &[64], Stored::F32)];
        assert!(text_pack_facts(&bad_rank, &cfg, Some(4))
            .err()
            .unwrap()
            .to_string()
            .contains("at least two"));
        let bad_group = [header("text_projection.weight", &[2, 3, 65], Stored::F32)];
        assert!(text_pack_facts(&bad_group, &cfg, Some(8))
            .err()
            .unwrap()
            .to_string()
            .contains("group-aligned"));
        let stored = [
            header("text_projection.weight", &[1, 5, 8], Stored::U32),
            header("text_projection.scales", &[1, 5, 1], Stored::BF16),
            header("text_projection.biases", &[1, 5, 1], Stored::BF16),
        ];
        assert!(text_pack_facts(&stored, &cfg, Some(4))
            .err()
            .unwrap()
            .to_string()
            .contains("2-D"));
        let stored = [
            header("text_projection.weight", &[5, 8], Stored::U32),
            header("text_projection.scales", &[5, 1], Stored::BF16),
            header("text_projection.biases", &[5, 1], Stored::BF16),
        ];
        let facts = text_pack_facts(&stored, &cfg, Some(8)).unwrap();
        assert!(
            facts.points.is_empty(),
            "already-packed ordinary loads remain no-op even when requested bits differ here"
        );
        assert_eq!(facts.retained, 180);
        let empty = [header("text_projection.weight", &[5, 0], Stored::F32)];
        let facts = text_pack_facts(&empty, &cfg, Some(4)).unwrap();
        assert_eq!(facts.points[0].scratch, 5 * crate::quantum::PAGE_BYTES);
        assert_eq!(facts.retained, 0);
    }
}
