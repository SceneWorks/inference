//! Weights-free conformance checks for the shared memory-strategy provider contract.

use gen_core::render::RenderPhaseIdentity;
use gen_core::{
    CfgBatching, FfnChunk, GenerationMemory, GraphEvalCadence, LoadSpec,
    MemoryBehaviorRegistration, MemoryBudget, MemoryCleanupSemantics, MemoryExecutionRegistration,
    MemoryPhase, MemoryProviderContract, MemoryRegistration, MemoryRunContext, MemoryRunOutcome,
    MemorySafetyDecision, MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport,
    PhaseObserver, Precision, PrefixKvCacheMode, ProviderRegistry,
};

mod contract;
pub use contract::*;

mod registry;
pub use registry::*;

mod registration;
use registration::*;
pub use registration::{check_memory_execution_fixture, check_memory_execution_registration};

#[cfg(test)]
mod tests;
