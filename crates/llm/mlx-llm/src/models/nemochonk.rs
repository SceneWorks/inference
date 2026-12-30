//! Native MLX execution for the verified Nano checkpoint.
#[cfg(feature = "model-inference-proof")]
#[cfg(test)]
mod proof;
pub(crate) mod decoder;
pub(crate) mod runtime;
pub(crate) mod vision;
pub(crate) mod weights;

use core_llm::Result as CoreResult;
use core_llm::{
    nemochonk::{
        generation::Session,
        memory::Backend,
        native::{self, Native},
    },
    LoadSpec, TextLlm,
};
fn available() -> CoreResult<u64> {
    core_llm::effective_memory_budget(
        core_llm::available_host_memory_bytes(),
        crate::provider::load_memory_budget()?,
    )
}
pub(crate) fn load(spec: &LoadSpec) -> CoreResult<Box<dyn TextLlm>> {
    native::validate_load(spec)?;
    decoder::admit_device()?;
    mlx_rs::memory::clear_cache();
    native::load(
        spec,
        crate::provider::PROVIDER_ID,
        available()?,
        runtime::Runtime::load,
    )
}

impl Native for runtime::Runtime {
    const BACKEND: Backend = Backend::Mlx;
    const CHUNK: usize = decoder::TILE;
    fn headroom(&self) -> CoreResult<u64> {
        available()
    }
    fn resident_bytes(&self) -> u64 {
        self.resident_bytes()
    }
    fn cache_bytes(&self) -> u64 {
        self.live_cache_bytes()
    }
    fn clear(&self) {
        self.clear_prefix_cache()
    }
    fn synchronize(&self) -> CoreResult<()> {
        self.synchronize()
    }
    fn session(&self, limit: u64) -> impl Session + '_ {
        self.session_with_cache_limit(limit)
    }
}
