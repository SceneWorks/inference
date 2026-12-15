//! Family-facing entry points of Normalized Attention Guidance. See [`gen_core::nag`] for how a
//! family declares its rows.
use mlx_rs::Array;

use crate::attention::{AttentionOp, AttnInputs, AttnPolicy};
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
    crate::image_execution::scalar("nag.attention.phi", nag.config.phi);
    crate::image_execution::scalar("nag.attention.tau", nag.config.tau);
    crate::image_execution::scalar("nag.attention.alpha", nag.config.alpha);
    Ok(guided)
}
