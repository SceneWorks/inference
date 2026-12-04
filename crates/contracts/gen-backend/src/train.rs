//! Autodiff and parameter-collection seam for backend-generic training (`SW-7025`, DEC-1c §7).
//!
//! Separates gradient computation from inference [`LayerBackend`] so
//! inference-only crates never carry training/autodiff overhead while Pilot B LoRA training can
//! unify over MLX functional `value_and_grad` and Candle autograd tapes under
//! `OpMode::Composable`.

use crate::layers::LayerBackend;
use crate::tensor::TensorBackend;

/// Named trainable parameter entry owned or borrowed from a model graph.
#[derive(Clone, Debug)]
pub struct TrainableParam<T> {
    pub name: String,
    pub tensor: T,
}

/// Parameter traversal and replacement contract shared between functional (MLX tree-flatten) and
/// tape-based (`candle_core::VarMap`) parameter collections.
pub trait ParameterSet<B: TensorBackend> {
    /// Collect named trainable parameters in deterministic module order.
    fn named_params(&self) -> Vec<TrainableParam<B::Tensor>>;

    /// Apply updated parameter values by name.
    fn update_params(&mut self, updates: &[(&str, B::Tensor)]) -> Result<(), B::Error>;
}

/// Gradient-capable extension of [`LayerBackend`] for training loops (`SW-7025`).
pub trait AutodiffBackend: LayerBackend {
    /// Backend gradient container mapping parameter names / tensors to gradients.
    type GradStore;

    /// Evaluate scalar loss and compute parameter gradients in one backend-appropriate step
    /// (functional `value_and_grad` on MLX; tape forward + reverse accumulation on Candle).
    fn compute_loss_and_grads<M: ParameterSet<Self>, F>(
        &self,
        model: &mut M,
        loss_fn: F,
    ) -> Result<(f32, Self::GradStore), Self::Error>
    where
        F: FnMut(&Self, &M) -> Result<Self::Tensor, Self::Error>;

    /// Look up the gradient tensor computed for parameter `(name, tensor)` if non-zero.
    fn grad_of(
        &self,
        grads: &Self::GradStore,
        name: &str,
        tensor: &Self::Tensor,
    ) -> Result<Option<Self::Tensor>, Self::Error>;

    /// Execute an activation-checkpointed segment (`mlx_rs::transforms::checkpoint` on MLX or
    /// recomputed forward on Candle) inside `OpMode::Composable`.
    fn checkpointed<F>(&self, body: F) -> Result<Self::Tensor, Self::Error>
    where
        F: FnOnce() -> Result<Self::Tensor, Self::Error>;
}
