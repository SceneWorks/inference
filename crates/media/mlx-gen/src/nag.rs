//! Family-facing entry points of Normalized Attention Guidance. See [`gen_core::nag`] for how a
//! family declares its rows.
use crate::attention::{
    sdpa_budgeted_bhsd, slice_axis, AttentionOp, AttentionPlan, AttnInputs, AttnPolicy,
};
use crate::{Error, Result};
use mlx_rs::{ops::concatenate_axis, Array};

/// [`AttentionOp::attend`] for inputs that carry a NAG declaration. Also records the applied controls
/// in the image execution identity, which the layers crate cannot see.
pub fn attend(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<Array> {
    let Some(nag) = inputs.nag else {
        return Err(Error::Unsupported(
            "NAG attention requires a row layout".into(),
        ));
    };
    let guided = AttentionOp::attend(inputs, policy)?;
    crate::image_execution::scalar("nag.attention.phi", nag.config.phi);
    crate::image_execution::scalar("nag.attention.tau", nag.config.tau);
    crate::image_execution::scalar("nag.attention.alpha", nag.config.alpha);
    Ok(guided)
}

/// Maximum rows of either target-attention branch kept through the FP32 combine.
pub const ROWS: i32 = 128;

/// Evaluate both attention domains against identical projected and rotated target Q.
/// Each graph cut bounds FP32 normalization temporaries independently of the image size.
pub fn guided_target(
    q: &Array,
    positive_kv: (&Array, &Array),
    negative_kv: (&Array, &Array),
    scale: f32,
    plan: AttentionPlan<'_>,
    config: &gen_core::NagConfig,
) -> Result<Array> {
    let [b, heads, rows, dim]: [i32; 4] = q
        .shape()
        .try_into()
        .map_err(|_| Error::Msg("NAG target queries must have BHSD shape".into()))?;
    if rows <= 0 {
        return Err(Error::Msg("NAG requires a nonempty image target".into()));
    }
    let mut outputs = Vec::new();
    for start in (0..rows).step_by(ROWS as usize) {
        if plan.cancel.is_some_and(|flag| flag.is_cancelled()) {
            return Err(Error::Canceled);
        }
        let n = (rows - start).min(ROWS);
        let query = slice_axis(q, 2, start, n)?;
        let attend = |(k, v): (&Array, &Array)| -> Result<Array> {
            Ok(sdpa_budgeted_bhsd(&query, k, v, scale, None, plan)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, n, heads * dim])?)
        };
        let guided = gen_core::guidance::normalized_attention_guidance(
            &crate::sampler::MlxLatentOps,
            &attend(positive_kv)?,
            &attend(negative_kv)?,
            &[b as usize, n as usize, (heads * dim) as usize],
            config,
        )?;
        crate::exec_policy::materialize(&guided)?;
        outputs.push(
            guided
                .reshape(&[b, n, heads, dim])?
                .transpose_axes(&[0, 2, 1, 3])?,
        );
    }
    // Bind effective controls to the actual attention operation in completed execution identities.
    crate::image_execution::scalar("nag.attention.phi", config.phi);
    crate::image_execution::scalar("nag.attention.tau", config.tau);
    crate::image_execution::scalar("nag.attention.alpha", config.alpha);
    Ok(concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 2)?)
}
