//! Where weights come from: `WeightsSource`, component ids, and bounded file-identity fingerprints.

/// Conditional [`LoadSpec::components`](super::LoadSpec::components) id used when [`LoadSpec::weights`](super::LoadSpec::weights) is a single-file DiT.
///
/// A provider whose ordinary form is a multi-component snapshot can keep the same provider id and
/// accept `WeightsSource::File(dit)` by taking the tokenizer/text-encoder/VAE/config companion from
/// `components[BASE_SNAPSHOT_COMPONENT] = WeightsSource::Dir(snapshot)`. The component is conditional
/// on the `File` source form, so it is intentionally not listed in a descriptor's unconditional
/// `required_components` set.
pub const BASE_SNAPSHOT_COMPONENT: &str = "base_snapshot";

/// Optional request-selected decoder weights. A consumer stages this only when it selects an
/// alternate decoder; an absent entry preserves the provider's native decoder exactly.
pub const VAE_COMPONENT: &str = "vae";

/// Optional learned two-stage LTX latent upscaler. Providers may also resolve
/// the canonical co-located `upsampler.safetensors`, so this is not an
/// unconditional descriptor requirement.
pub const LTX_SPATIAL_UPSCALER_COMPONENT: &str = "spatial_upscaler";

/// Optional in-place ComfyUI text-encoder file paired with a single-file DiT.
pub const COMFYUI_TEXT_ENCODER_COMPONENT: &str = "comfyui_text_encoder";

/// Optional in-place ComfyUI VAE file paired with a single-file DiT.
pub const COMFYUI_VAE_COMPONENT: &str = "comfyui_vae";

/// Candle Krea's optional community INT8-ConvRot DiT checkpoint.
///
/// This is a DiT replacement, not a text encoder. Older Krea loads overloaded
/// [`LoadSpec::text_encoder`](super::LoadSpec::text_encoder) with this file; keeping it in the named component map preserves the
/// provider-specific optionality while leaving the typed text-encoder slot available for its declared
/// purpose.
pub const KREA_CONVROT_DIT_COMPONENT: &str = "krea_convrot_dit";

#[cfg(test)]
pub(super) use core_llm::source::path_component_fingerprints;
pub(super) use core_llm::source::stat_fingerprint;
#[cfg(target_vendor = "apple")]
pub(super) use core_llm::source::PathComponentFingerprint;
/// Where a model's weights come from — unified directly with [`core_llm::WeightsSource`]
/// (XL-2 axis 4 / AP9).
pub use core_llm::source::{FileStatFingerprint, ResolvedFileIdentity, WeightsSource};

// These helpers are private to the Apple guarded seal path. The native cross-platform
// algorithms above remain unchanged, including their metadata/error ordering.
#[cfg(target_vendor = "apple")]
use std::path::Path;
#[cfg(target_vendor = "apple")]
pub(super) fn bounded_stat_fingerprint(
    path: &Path,
    follow: bool,
    next: &mut dyn FnMut(u64) -> crate::Result<()>,
) -> crate::Result<FileStatFingerprint> {
    use crate::source_inventory::bounded_fs as fs;
    let stat = fs::stat(path, follow, next)?;
    let is_symlink = !follow && fs::is_link(&stat);
    let seconds = stat.st_mtime;
    let modified = if seconds >= 0 {
        std::time::UNIX_EPOCH.checked_add(std::time::Duration::from_secs(seconds as u64))
    } else {
        std::time::UNIX_EPOCH.checked_sub(std::time::Duration::from_secs(seconds.unsigned_abs()))
    }
    .and_then(|time| time.checked_add(std::time::Duration::from_nanos(stat.st_mtime_nsec as u64)));
    Ok(FileStatFingerprint {
        size: stat.st_size as u64,
        modified,
        is_symlink,
        symlink_target: if is_symlink {
            Some(fs::read_link(path, next)?)
        } else {
            None
        },
        device: stat.st_dev as u64,
        inode: stat.st_ino,
        changed_seconds: stat.st_ctime,
        changed_nanoseconds: stat.st_ctime_nsec,
    })
}
#[cfg(target_vendor = "apple")]
pub(super) fn bounded_clone_stat(
    source: &FileStatFingerprint,
    next: &mut dyn FnMut(u64) -> crate::Result<()>,
) -> crate::Result<FileStatFingerprint> {
    use crate::source_inventory::bounded_fs as fs;
    Ok(FileStatFingerprint {
        size: source.size,
        modified: source.modified,
        is_symlink: source.is_symlink,
        symlink_target: source
            .symlink_target
            .as_deref()
            .map(|p| fs::copy_path(p, next))
            .transpose()?,
        device: source.device,
        inode: source.inode,
        changed_seconds: source.changed_seconds,
        changed_nanoseconds: source.changed_nanoseconds,
    })
}
#[cfg(target_vendor = "apple")]
pub(super) fn bounded_path_components(
    path: &Path,
    next: &mut dyn FnMut(u64) -> crate::Result<()>,
) -> crate::Result<Vec<PathComponentFingerprint>> {
    use crate::source_inventory::bounded_fs as fs;
    let count = path
        .ancestors()
        .skip(1)
        .filter(|p| !p.as_os_str().is_empty())
        .count();
    let mut result = fs::vec(count, next)?;
    for parent in path
        .ancestors()
        .skip(1)
        .filter(|p| !p.as_os_str().is_empty())
    {
        let metadata = fs::stat(parent, false, next)?;
        let is_symlink = fs::is_link(&metadata);
        result.push(PathComponentFingerprint {
            path: fs::copy_path(parent, next)?,
            is_symlink,
            symlink_target: if is_symlink {
                Some(fs::read_link(parent, next)?)
            } else {
                None
            },
            device: metadata.st_dev as u64,
            inode: metadata.st_ino,
        });
    }
    result.reverse();
    Ok(result)
}

/// ArcInner is repr(C) { strong: AtomicUsize, weak: AtomicUsize, data: T }
/// (alloc/src/sync.rs). This is its actual payload layout, NOT Layout<Arc<T>>.
#[cfg(target_vendor = "apple")]
pub(crate) fn bounded_arc_layout<T>() -> crate::Result<u64> {
    std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize; 2]>()
        .extend(std::alloc::Layout::new::<T>())
        .map(|(layout, _)| layout.pad_to_align().size() as u64)
        .map_err(|_| crate::source_inventory::bounded_fs::overflow())
}
