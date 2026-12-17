//! Request settings for MiniMax-H3 scene protection (SW-7532).

use crate::h3_continuity::H3CarryState;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct H3Protection {
    pub scene: H3SceneSource,
    pub front: Option<H3SceneAnchor>,
    pub trailing: Option<H3SceneAnchor>,
    /// Amount of noise at the start of the carried video, before the spatially uniform
    /// temporal taper and the video's current sigma are applied. Zero disables it.
    pub context_noise: f32,
    pub attention: Option<H3ProtectionAttention>,
}

impl H3Protection {
    pub fn is_identity(&self) -> bool {
        self.scene == H3SceneSource::Inherit
            && self.front.is_none()
            && self.trailing.is_none()
            && self.context_noise == 0.0
            && self
                .attention
                .as_ref()
                .is_none_or(|attention| attention.balance == 1.0)
    }

    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        if !self.context_noise.is_finite() {
            return Some(("h3_protection_context_noise", self.context_noise));
        }
        self.attention
            .as_ref()
            .filter(|attention| !attention.balance.is_finite())
            .map(|attention| ("h3_protection_attention_balance", attention.balance))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum H3SceneSource {
    /// Use the continuation input's recorded scene independently of its motion tail.
    #[default]
    Inherit,
    /// Select a compatible state's recorded scene while leaving inherited motion intact.
    Replace(H3CarryState),
    /// Start a new scene, taking a fresh reference from this render's first unheld plane.
    Reset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H3SceneAnchor {
    pub frame: H3SceneFrame,
    /// Zero-based denoising evaluation from which the model sees this anchor.
    pub start_step: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H3SceneFrame {
    Origin,
    Tail,
}

#[derive(Clone, Debug, PartialEq)]
pub struct H3ProtectionAttention {
    /// Multiplier of the scene group's odds within the existing scene + motion share.
    /// 1 leaves ordinary attention untouched.
    pub balance: f32,
    /// Zero-based transformer block indices.
    pub blocks: Vec<usize>,
}

impl H3ProtectionAttention {
    /// Experimental lighting blocks from the H3 continuity evaluation.
    pub fn lighting(balance: f32) -> Self {
        Self {
            balance,
            blocks: (31..=33).chain(36..=44).chain([47]).collect(),
        }
    }
}
