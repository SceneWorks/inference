//! PerceiverAttentionCA ×20 + the FLUX DiT injection (sc-3072). Port of
//! `pulid/encoders_transformer.py PerceiverAttentionCA` plus the `flux/model.py` injection schedule.
//!
//! Each `PerceiverAttentionCA` cross-attends the **image** tokens (queries) onto the IDFormer
//! `id_embedding` (keys/values): `img += id_weight · ca(id_embedding, img)`. 20 of them are injected
//! into the FLUX DiT — after every 2nd double block (10) and every 4th single block (10) — via the
//! generic `mlx_gen_flux::transformer::DitImageInjector` seam (no PuLID code in the flux crate).
//!
//! `ca_idx` runs 0..9 across the double injections then 10..19 across the single injections, exactly
//! matching the reference's shared running counter. LayerNorm ε=1e-5 (nn.LayerNorm default); the
//! factored `(q·s)@(k·s)` + f32-softmax attention is reproduced by MLX SDPA(scale=dim_head^-0.5).

use mlx_rs::fast::layer_norm;
use mlx_rs::ops::{multiply, split};
use mlx_rs::Array;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use mlx_gen::array::scalar;
use mlx_gen::attention::{sdpa_budgeted_bhsd, AttentionBudget, AttentionPlan};
use mlx_gen::conditioning::{
    BackendRefBundle, ConditioningModuleKind, ConditioningModuleSpec, ExtraKvSchedule,
    GeometryFreeEntry,
};
use mlx_gen::weights::{join, Weights};
use mlx_gen::{CancelFlag, Result};
use mlx_gen_flux::transformer::DitImageInjector;

const EPS: f32 = 1e-5;

/// Facts observed at the injector seam during one completed PuLID attempt.
#[derive(Default)]
pub(crate) struct CaActivity {
    forward_entered: AtomicBool,
    attention_used: AtomicBool,
    attention_chunked: AtomicBool,
}

impl CaActivity {
    pub(crate) fn record_forward(&self) {
        self.forward_entered.store(true, Ordering::Relaxed);
    }

    pub(crate) fn forward_entered(&self) -> bool {
        self.forward_entered.load(Ordering::Relaxed)
    }

    pub(crate) fn attention_used(&self) -> bool {
        self.attention_used.load(Ordering::Relaxed)
    }

    pub(crate) fn attention_chunked(&self) -> bool {
        self.attention_chunked.load(Ordering::Relaxed)
    }

    pub(crate) fn record_attention(
        &self,
        id_weight: f32,
        budget: AttentionBudget,
        b: i32,
        h: i32,
        sq: i32,
        sk: i32,
    ) {
        if id_weight == 0.0 {
            return;
        }
        self.attention_used.store(true, Ordering::Relaxed);
        if budget.query_block(b, h, sq, sk) < sq {
            self.attention_chunked.store(true, Ordering::Relaxed);
        }
    }
}

/// Cross-attention block: q from `latents` (image tokens, dim=3072), k/v from `x` (id_embedding,
/// kv_dim=2048). All linears bias-free.
///
/// **Shares its structure with [`crate::idformer`]'s `PerceiverAttention`** (same `norm1`/`norm2` +
/// `to_q`/`to_kv`/`to_out` weight keys, head split, `EPS = 1e-5`, SDPA `scale = dim_head^-0.5`, and
/// out-projection). They are kept as separate 1:1 mirrors of the two distinct upstream Python classes
/// (F-085). The **only** behavioral difference is the k/v source: here k/v come from `x` alone (the
/// id_embedding), whereas IDFormer's variant uses `cat(ctx, latents)`. Any change to the shared
/// plumbing — EPS, the SDPA scale, the bias-free linears, a future quantization path — must be applied
/// to **both** to preserve parity.
pub struct PerceiverAttentionCA {
    norm1_w: Array, // over kv_dim (id_embedding)
    norm1_b: Array,
    norm2_w: Array, // over dim (image)
    norm2_b: Array,
    to_q: mlx_gen::adapters::AdaptableLinear,
    to_kv: mlx_gen::adapters::AdaptableLinear,
    to_out: mlx_gen::adapters::AdaptableLinear,
    heads: i32,
    dim_head: i32,
}

impl PerceiverAttentionCA {
    pub fn from_weights(w: &Weights, prefix: &str, heads: i32, dim_head: i32) -> Result<Self> {
        Ok(Self {
            norm1_w: w.require(&join(prefix, "norm1.weight"))?.clone(),
            norm1_b: w.require(&join(prefix, "norm1.bias"))?.clone(),
            norm2_w: w.require(&join(prefix, "norm2.weight"))?.clone(),
            norm2_b: w.require(&join(prefix, "norm2.bias"))?.clone(),
            to_q: mlx_gen::quant::lin(
                w,
                &join(prefix, "to_q"),
                false,
                mlx_gen::quant::DEFAULT_GROUP_SIZE,
            )?,
            to_kv: mlx_gen::quant::lin(
                w,
                &join(prefix, "to_kv"),
                false,
                mlx_gen::quant::DEFAULT_GROUP_SIZE,
            )?,
            to_out: mlx_gen::quant::lin(
                w,
                &join(prefix, "to_out"),
                false,
                mlx_gen::quant::DEFAULT_GROUP_SIZE,
            )?,
            heads,
            dim_head,
        })
    }

    /// `id_embedding`: `[B, 32, kv_dim]`; `img`: `[B, S, dim]` → residual `[B, S, dim]`.
    pub fn forward(&self, id_embedding: &Array, img: &Array) -> Result<Array> {
        self.forward_with_attention(id_embedding, img, AttentionPlan::UNBOUNDED)
    }

    pub fn forward_with_attention(
        &self,
        id_embedding: &Array,
        img: &Array,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let x = layer_norm(id_embedding, Some(&self.norm1_w), Some(&self.norm1_b), EPS)?;
        let lat = layer_norm(img, Some(&self.norm2_w), Some(&self.norm2_b), EPS)?;
        let (b, s) = (lat.shape()[0], lat.shape()[1]);
        let n_kv = x.shape()[1];
        let (h, hd) = (self.heads, self.dim_head);

        let q = self.to_q.forward(&lat)?; // [B, S, inner]
        let kv = self.to_kv.forward(&x)?; // [B, 32, inner*2]
        let parts = split(&kv, 2, 2)?;
        let to_heads = |t: &Array, n: i32| -> Result<Array> {
            Ok(t.reshape(&[b, n, h, hd])?.transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = to_heads(&q, s)?;
        let k = to_heads(&parts[0], n_kv)?;
        let v = to_heads(&parts[1], n_kv)?;

        let scale = (hd as f32).powf(-0.5);
        let attn = sdpa_budgeted_bhsd(&q, &k, &v, scale, None, attention)?;
        let out = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, h * hd])?;
        self.to_out.forward(&out)
    }
}

/// Shared conditioning module specification for PuLID-FLUX (`COMP-5` / `SW-7008`).
///
/// PuLID IDFormer embeddings are strictly [`mlx_gen::conditioning::ConditioningGeometryClass::GeometryFree`] and carry
/// forward untouched across phase geometry transitions.
pub fn pulid_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::pulid("pulid_flux").with_proof_qualified()
}

/// The 20 CA modules + the bound `id_embedding`/`id_weight`, implementing the FLUX DiT injection
/// schedule. Build it for a given id_embedding (from the IDFormer) and inject during the denoise
/// forward via [`mlx_gen_flux::transformer::FluxTransformer::forward_injected`].
pub struct PulidCa {
    ca: Vec<PerceiverAttentionCA>,
    id_embedding: Array,
    id_weight: f32,
    double_schedule: ExtraKvSchedule,
    single_schedule: ExtraKvSchedule,
    bounded_attention: bool,
    cancel: CancelFlag,
    activity: Option<Arc<CaActivity>>,
}

impl PulidCa {
    /// `prefix` = `"pulid_ca"`. `num_double_blocks`/`num_single_blocks` are the FLUX DiT block counts
    /// (19 / 38) — used to assert the module count and compute the shared ca_idx base.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        id_embedding: Array,
        id_weight: f32,
        num_double_blocks: usize,
        num_single_blocks: usize,
    ) -> Result<Self> {
        let double_schedule = ExtraKvSchedule::EveryN {
            stride: 2,
            max_blocks: num_double_blocks,
            slot_offset: 0,
        };
        let n_double_inject = double_schedule.num_slots();
        let single_schedule = ExtraKvSchedule::EveryN {
            stride: 4,
            max_blocks: num_single_blocks,
            slot_offset: n_double_inject,
        };
        let num_ca = n_double_inject + single_schedule.num_slots();
        let ca = (0..num_ca)
            .map(|i| PerceiverAttentionCA::from_weights(w, &join(prefix, &i.to_string()), 16, 128))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            ca,
            id_embedding,
            id_weight,
            double_schedule,
            single_schedule,
            bounded_attention: false,
            cancel: CancelFlag::default(),
            activity: None,
        })
    }

    pub fn with_bounded_attention(mut self, cancel: CancelFlag, enabled: bool) -> Self {
        self.cancel = cancel;
        self.bounded_attention = enabled;
        self
    }

    pub(crate) fn with_activity(mut self, activity: Arc<CaActivity>) -> Self {
        self.activity = Some(activity);
        self
    }

    fn attention(&self) -> AttentionPlan<'_> {
        if self.bounded_attention {
            AttentionPlan::budgeted(AttentionBudget::CONSTRAINED).with_cancel(&self.cancel)
        } else {
            AttentionPlan::UNBOUNDED
        }
    }

    pub fn num_ca(&self) -> usize {
        self.ca.len()
    }

    /// Wrap this PuLID identity embedding as a geometry-free entry inside a shared
    /// [`BackendRefBundle`] (`COMP-5`).
    pub fn as_ref_bundle(&self) -> BackendRefBundle<(), Array> {
        let mut bundle = BackendRefBundle::new();
        bundle
            .inner_mut()
            .push_geometry_free(GeometryFreeEntry::new(
                "pulid_flux",
                ConditioningModuleKind::Pulid,
                self.id_embedding.clone(),
            ));
        bundle
    }

    /// The CA module index injected after double block `idx` (when `idx % double_interval == 0`).
    fn double_ca_idx(&self, idx: usize) -> Option<usize> {
        self.double_schedule.slot_index(idx)
    }

    /// The CA module index injected after single block `idx` (when `idx % single_interval == 0`),
    /// continuing the shared counter after the double injections.
    fn single_ca_idx(&self, idx: usize) -> Option<usize> {
        self.single_schedule.slot_index(idx)
    }

    fn scaled(&self, r: Array) -> Result<Array> {
        Ok(multiply(&r, &scalar(self.id_weight).as_dtype(r.dtype())?)?)
    }
}

impl DitImageInjector for PulidCa {
    fn after_double(&self, block_idx: usize, img_hidden: &Array) -> Result<Option<Array>> {
        if let Some(activity) = &self.activity {
            activity.record_forward();
        }
        if self.id_weight == 0.0 {
            return Ok(None); // bit-identical to plain FLUX
        }
        match self.double_ca_idx(block_idx) {
            Some(ca_idx) => {
                let attention = self.attention();
                let residual = self.ca[ca_idx].forward_with_attention(
                    &self.id_embedding,
                    img_hidden,
                    attention,
                )?;
                self.record_attention(&self.ca[ca_idx], img_hidden, attention);
                Ok(Some(self.scaled(residual)?))
            }
            None => Ok(None),
        }
    }

    fn injects_after_single(&self, block_idx: usize) -> bool {
        self.id_weight != 0.0 && self.single_ca_idx(block_idx).is_some()
    }

    fn after_single(&self, block_idx: usize, img_tokens: &Array) -> Result<Option<Array>> {
        if self.id_weight == 0.0 {
            return Ok(None);
        }
        match self.single_ca_idx(block_idx) {
            Some(ca_idx) => {
                let attention = self.attention();
                let residual = self.ca[ca_idx].forward_with_attention(
                    &self.id_embedding,
                    img_tokens,
                    attention,
                )?;
                self.record_attention(&self.ca[ca_idx], img_tokens, attention);
                Ok(Some(self.scaled(residual)?))
            }
            None => Ok(None),
        }
    }
}

impl PulidCa {
    fn record_attention(
        &self,
        ca: &PerceiverAttentionCA,
        image: &Array,
        attention: AttentionPlan<'_>,
    ) {
        if let Some(activity) = &self.activity {
            let shape = image.shape();
            activity.record_attention(
                self.id_weight,
                attention.budget,
                shape[0],
                ca.heads,
                shape[1],
                self.id_embedding.shape()[1],
            );
        }
    }
}

#[cfg(test)]
mod activity_tests {
    use super::*;

    #[test]
    fn zero_strength_and_small_shapes_do_not_claim_chunked_ca() {
        let activity = CaActivity::default();
        activity.record_forward();
        activity.record_attention(0.0, AttentionBudget::CONSTRAINED, 1, 16, 1024, 32);
        assert!(activity.forward_entered());
        assert!(!activity.attention_used());
        assert!(!activity.attention_chunked());

        activity.record_attention(1.0, AttentionBudget::CONSTRAINED, 1, 16, 1024, 32);
        assert!(activity.attention_used());
        assert!(!activity.attention_chunked());

        activity.record_attention(1.0, AttentionBudget::CONSTRAINED, 1, 16, 1_000_000, 32);
        assert!(activity.attention_chunked());
    }

    #[test]
    fn pulid_conditioning_module_spec_is_geometry_free_and_schedule_matches_flux() {
        let spec = pulid_module_spec();
        assert_eq!(
            spec.geometry_class(),
            mlx_gen::conditioning::ConditioningGeometryClass::GeometryFree
        );
        assert!(spec.supports_geometry_transition());

        let double_sched = ExtraKvSchedule::EveryN {
            stride: 2,
            max_blocks: 19,
            slot_offset: 0,
        };
        let single_sched = ExtraKvSchedule::EveryN {
            stride: 4,
            max_blocks: 38,
            slot_offset: double_sched.num_slots(),
        };
        assert_eq!(double_sched.num_slots(), 10);
        assert_eq!(single_sched.num_slots(), 10);
        assert_eq!(double_sched.slot_index(0), Some(0));
        assert_eq!(double_sched.slot_index(1), None);
        assert_eq!(double_sched.slot_index(18), Some(9));
        assert_eq!(single_sched.slot_index(0), Some(10));
        assert_eq!(single_sched.slot_index(36), Some(19));
    }
}
