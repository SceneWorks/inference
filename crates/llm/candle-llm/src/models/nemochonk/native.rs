use super::{Runtime, CHUNK};
use core_llm::Result as CoreResult;
use core_llm::{
    nemochonk::{
        generation::Session,
        memory::Backend,
        native::{self, Native},
    },
    LoadSpec, TextLlm,
};

pub(crate) fn load(spec: &LoadSpec) -> CoreResult<Box<dyn TextLlm>> {
    native::validate_load(spec)?;
    if !cfg!(feature = "cuda") {
        return Err(core_llm::Error::Unsupported(
            "Nano requires a CUDA build of candle-llm".into(),
        ));
    }

    let device = crate::device::select_device().map_err(core_llm::Error::backend)?;
    if !device.is_cuda() {
        return Err(core_llm::Error::Unsupported(
            "Nano requires a native CUDA device".into(),
        ));
    }
    let available = crate::provider::nano_headroom(&device)?;
    native::load(
        spec,
        crate::provider::PROVIDER_ID,
        available,
        |snapshot, spec| Runtime::load(snapshot, &device, spec),
    )
}

impl Native for Runtime {
    const BACKEND: Backend = Backend::Cuda;
    const CHUNK: usize = CHUNK;
    fn headroom(&self) -> CoreResult<u64> {
        crate::provider::nano_headroom(self.model.weights().device())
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
        self.drain_device()
    }
    fn session(&self, limit: u64) -> impl Session + '_ {
        self.session_with_cache_limit(limit)
    }
}
