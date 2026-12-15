//! Family-facing entry points of Normalized Attention Guidance. See [`gen_core::nag`] for how a
//! family declares its rows.
use mlx_rs::Array;

use crate::attention::{AttentionOp, AttnInputs, AttnPolicy};
use crate::gen_core::NagConfig;
use crate::{Error, Result};

/// [`AttentionOp::attend`] for inputs that carry a NAG declaration. Also records the applied controls
/// in the image execution identity, which the layers crate cannot see.
pub fn attend(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<Array> {
    let Some(nag) = inputs.nag else {
        return Err(Error::Unsupported(
            "NAG attention requires a row layout".into(),
        ));
    };
    let guided = AttentionOp::attend(inputs, policy)?;
    for (name, value) in applied_controls(nag.config) {
        crate::image_execution::scalar(name, value);
    }
    Ok(guided)
}

/// The execution-identity scalars [`attend`] records for `config`.
pub fn applied_controls(config: &NagConfig) -> [(&'static str, f32); 3] {
    [
        ("nag.attention.phi", config.phi),
        ("nag.attention.tau", config.tau),
        ("nag.attention.alpha", config.alpha),
    ]
}
