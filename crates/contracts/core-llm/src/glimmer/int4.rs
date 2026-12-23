//! Pinned Glimmer INT4 QAT recipe and on-disk layout. See [super::Tier::sidecars].

pub const KV_GROUP: usize = 32;
/// Smallest positive binary16 subnormal.
pub const MIN_SCALE: f32 = 1.0 / 16_777_216.0;
/// Maximum number of positions in a decoded global attention tile.
pub const KV_TILE: usize = 256;
/// FP16 scales and offsets per head and token, for K and V together.
pub const KV_METADATA: usize = 4 * super::HEAD_DIM / KV_GROUP;
/// Packed global K and V bytes per layer per token across all KV heads.
pub const KV_BYTES: usize = super::KV_HEADS * (super::HEAD_DIM + KV_METADATA * 2);
