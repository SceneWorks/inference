//! Driver stream-ordered memory-pool introspection — the accurate VRAM counters for a CUDA render
//! (sc-12818, hoisted and widened by SC-15792).
//!
//! candle 0.10 allocates every tensor through `cuMemAllocAsync` on the device's stream, which CUDA
//! specifies draws from that device's **current** pool. The driver tracks that pool's occupancy
//! continuously, so its attributes are candle's real memory behaviour rather than a sample of it.
//!
//! # Why not `nvidia-smi` sampling
//!
//! `crate::testkit::PeakSampler` polls `nvidia-smi memory.used` every ~40 ms and therefore misses
//! sub-poll transients — the brief im2col / VAE-decode / attention spikes the pool allocates and
//! releases between polls. That understated the Wan A14B peak ~2x. `USED_MEM_HIGH` is a continuous
//! high-water and does not.
//!
//! # The four counters are not interchangeable, and the difference decides answers
//!
//! | counter | what it is | MLX analogue |
//! |---|---|---|
//! | [`used`](MemPool::used) | bytes currently live in the pool | `get_active_memory` |
//! | [`used_high`](MemPool::used_high) | high-water of concurrently-live bytes | `get_peak_memory` |
//! | [`reserved`](MemPool::reserved) | bytes the pool holds FROM THE DRIVER (live + cached-free) | — |
//! | [`reserved_high`](MemPool::reserved_high) | high-water of driver-reserved bytes | — |
//!
//! **RESERVED is the unit an admission gate reads.** `nvidia-smi memory.used` reports driver-reserved
//! bytes, so `gpu::nvidia_smi_min_free_gib` and `testkit::VramProbe` both consume
//! RESERVED. It runs materially above USED — measured at 48% higher for a single 107.9 MiB rung-4
//! block (SC-15791). A peak reported in USED and compared against a gate reading RESERVED is an
//! apples-to-oranges pass.
//!
//! Reading only USED also produces the wrong answer to "did the memory come back?". Measured on a
//! bare drop with no synchronize: USED falls to 0 while RESERVED stays at 160.0 MiB and
//! driver-visible free recovers **0.0 MiB**. See [`release_threshold`](MemPool::release_threshold).
//!
//! # Two traps, both of which have already produced a plausible-looking wrong number
//!
//! 1. **[`device_default`](MemPool::device_default) is the wrong handle under a custom pool.** A
//!    capped pool installed as the device's *current* pool via `cuDeviceSetMemPool` (the sc-16091
//!    small-card method) receives every allocation, while the *default* pool reports ~0 — so
//!    "the peak stayed within budget" becomes trivially true. Use [`MemPool::from_raw`] with the
//!    capped pool's own handle.
//! 2. **Reset the watermarks only after the device and pool are quiesced.** The high-water attributes
//!    are write-to-zero, and zeroing one while the pool still physically holds pages makes it snap
//!    straight back to the current reserved value — so the next measurement silently inherits the
//!    previous phase's. SC-15791's first sweep reported window 1's reserved peak as the fully-resident
//!    control's figure for exactly this reason.
//!
//! Every accessor returns `Option`/`bool` rather than a defaulted number: a silent zero lets a broken
//! probe print a plausible report and bank a green. In a measurement context `unwrap_or(0)` re-creates
//! that hazard — prefer `expect`.

use std::ffi::c_void;

use candle_core::cuda::cudarc::driver::sys;

/// A handle to a CUDA stream-ordered memory pool.
///
/// `Copy`-cheap and inert: it borrows nothing and owns nothing, so dropping it never destroys the
/// pool. Obtain the one candle actually allocates from with [`device_default`](Self::device_default),
/// or wrap an explicitly created pool with [`from_raw`](Self::from_raw) — read trap 1 in the module
/// docs before assuming the former.
#[derive(Clone, Copy)]
pub struct MemPool(sys::CUmemoryPool);

impl MemPool {
    /// The device's current pool, including a custom capped pool installed by the runner.
    /// Reading the default pool would falsely report near-zero use in that configuration.
    pub fn device_current(ordinal: i32) -> Option<Self> {
        let dev = device_handle(ordinal)?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: `dev` is a valid device handle from `device_handle`; `pool` is a live out-pointer.
        (unsafe { sys::cuDeviceGetMemPool(&mut pool, dev) } == sys::CUresult::CUDA_SUCCESS)
            .then_some(Self(pool))
    }

    /// The **default** stream-ordered pool for logical device `ordinal`, or `None` on any driver
    /// error.
    ///
    /// `cuInit` is idempotent (candle calls it too), so this is safe to run before candle builds its
    /// context — the default pool is a stable per-device handle, unaffected by context retain.
    ///
    /// The ordinal is candle's **logical** device: the driver API honours `CUDA_VISIBLE_DEVICES`, so
    /// logical 0 is the card candle renders on, NOT `testkit::probe_gpu`'s physical
    /// nvidia-smi ordinal.
    ///
    /// **This is not the right handle if something has installed a custom current pool** — see trap 1
    /// in the module docs.
    pub fn device_default(ordinal: i32) -> Option<Self> {
        let dev = device_handle(ordinal)?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: `dev` is a valid device handle from `device_handle`; `pool` is a live out-pointer.
        (unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, dev) } == sys::CUresult::CUDA_SUCCESS)
            .then_some(Self(pool))
    }

    /// Wrap a pool handle the caller already owns — an explicitly created pool, typically one carrying
    /// a `CUmemPoolProps.maxSize` cap and installed as the device's current pool to emulate a smaller
    /// card (sc-16091).
    ///
    /// # Safety
    ///
    /// `pool` must be a live `CUmemoryPool` handle that outlives every use of the returned
    /// `MemPool` (and of its copies): the safe accessors pass it straight to
    /// `cuMemPoolGetAttribute` / `cuMemPoolSetAttribute` / `cuMemPoolTrimTo`.
    pub unsafe fn from_raw(pool: sys::CUmemoryPool) -> Self {
        Self(pool)
    }

    /// The raw handle, for driver calls this type does not wrap.
    pub fn raw(&self) -> sys::CUmemoryPool {
        self.0
    }

    fn attr(&self, which: sys::CUmemPool_attribute) -> Option<u64> {
        let mut value: u64 = 0;
        let ok = unsafe {
            sys::cuMemPoolGetAttribute(self.0, which, (&mut value as *mut u64).cast::<c_void>())
                == sys::CUresult::CUDA_SUCCESS
        };
        ok.then_some(value)
    }

    fn set_attr(&self, which: sys::CUmemPool_attribute, mut value: u64) -> bool {
        unsafe {
            sys::cuMemPoolSetAttribute(self.0, which, (&mut value as *mut u64).cast::<c_void>())
                == sys::CUresult::CUDA_SUCCESS
        }
    }

    /// Bytes currently **live** in the pool.
    pub fn used(&self) -> Option<u64> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
    }

    /// High-water of concurrently-live pool bytes — the true concurrent-live peak.
    pub fn used_high(&self) -> Option<u64> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH)
    }

    /// Bytes the pool currently holds from the driver (live + cached-free).
    pub fn reserved(&self) -> Option<u64> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
    }

    /// High-water of driver-reserved bytes — **the peak in the admission gate's own unit.**
    pub fn reserved_high(&self) -> Option<u64> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)
    }

    /// Bytes the pool may retain across a synchronization before returning them to the driver.
    ///
    /// Load-bearing for any "does the memory come back?" claim: neither candle nor cudarc sets this,
    /// so it sits at the driver default of **0** — release everything on every synchronize. That is
    /// why a bare drop decrements USED immediately while driver-visible free recovers nothing until
    /// the next synchronize, and why [`trim`](Self::trim) has nothing to do and must not be credited
    /// with the recovery (SC-15791).
    pub fn release_threshold(&self) -> Option<u64> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)
    }

    /// Set [`release_threshold`](Self::release_threshold). Returns whether the write landed.
    /// Prefer [`retain`], which restores it.
    pub fn set_release_threshold(&self, bytes: u64) -> bool {
        self.set_attr(
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            bytes,
        )
    }

    /// Reset both high-water marks to zero. Returns whether both writes landed.
    ///
    /// Quiesce first — see trap 2 in the module docs.
    pub fn reset_high_water(&self) -> bool {
        self.set_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, 0)
            && self.set_attr(
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
                0,
            )
    }

    /// Reset only the concurrently-live byte high-water mark.
    ///
    /// This is the operation-window primitive: callers snapshot [`used`](Self::used), reset this
    /// watermark, execute one serialized operation, then read [`used_high`](Self::used_high).
    /// Unlike [`reset_high_water`](Self::reset_high_water), it deliberately preserves the
    /// process-wide RESERVED high-water used by admission and whole-generation evidence.
    pub fn reset_used_high_water(&self) -> bool {
        self.set_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, 0)
    }

    /// Return cached-free pool pages to the driver. Success is NOT the same as having freed anything:
    /// at a [`release_threshold`](Self::release_threshold) of 0 there is no retained cache to return,
    /// so on a stock candle setup this is a **no-op**.
    pub fn trim(&self) -> bool {
        unsafe { sys::cuMemPoolTrimTo(self.0, 0) == sys::CUresult::CUDA_SUCCESS }
    }
}

/// Overlapping [`retain`] scopes per device: how many are open, and the threshold the first found.
static RETAINING: std::sync::Mutex<std::collections::BTreeMap<usize, (usize, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A scope in which the device's pool keeps freed memory across synchronizations ([`retain`]).
#[must_use = "the pool returns to releasing on every synchronize when this drops"]
pub struct PoolRetention {
    device: candle_core::CudaDevice,
    pool: MemPool,
    ordinal: usize,
    poisoned: bool,
}

impl PoolRetention {
    /// End the scope after a poison error: the threshold is restored, but nothing waits on the
    /// device (`PIPE-15`).
    pub fn abandon(mut self) {
        self.poisoned = true;
    }
}

/// Keep the memory `device`'s current pool frees until the returned scope drops, instead of
/// handing it back to the driver at every synchronize.
///
/// At the driver's default release threshold of 0 a step that synchronizes after every transformer
/// block (for cancellation) unmaps and remaps that block's whole working set each time. On Windows
/// (WDDM) that mapping runs on the host at roughly the size of the block's outputs, so it costs more
/// than the block's own arithmetic, and more again when the CPU is busy.
///
/// Opening the first scope releases what was already free, and a step's blocks reuse one another's
/// buffers, so the pool settles at the step's own peak.
/// Dropping the last open scope restores the threshold it found, synchronizes and trims, so whatever
/// runs next (a decoder, an admission check, another process) sees the memory come back.
///
/// `None` (nothing changes) off CUDA or when the driver refuses the attribute.
pub fn retain(device: &candle_core::Device) -> Option<PoolRetention> {
    let candle_core::Device::Cuda(device) = device else {
        return None;
    };
    let context = device.cuda_stream().context().clone();
    context.bind_to_thread().ok()?;
    let ordinal = context.ordinal();
    let pool = MemPool::device_current(i32::try_from(ordinal).ok()?)?;
    let mut open = RETAINING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((scopes, _)) = open.get_mut(&ordinal) {
        *scopes += 1;
    } else {
        let found = pool.release_threshold()?;
        // Hand back what earlier phases freed, or the scope would hold their pages as well.
        device.cuda_stream().synchronize().ok()?;
        if !pool.set_release_threshold(u64::MAX) {
            return None;
        }
        open.insert(ordinal, (1, found));
    }
    Some(PoolRetention {
        device: device.clone(),
        pool,
        ordinal,
        poisoned: false,
    })
}

impl Drop for PoolRetention {
    fn drop(&mut self) {
        let mut open = RETAINING.lock().unwrap_or_else(|e| e.into_inner());
        let Some((scopes, found)) = open.get_mut(&self.ordinal) else {
            return;
        };
        *scopes -= 1;
        if *scopes > 0 {
            return;
        }
        let found = *found;
        open.remove(&self.ordinal);
        let stream = self.device.cuda_stream();
        let _ = stream.context().bind_to_thread();
        self.pool.set_release_threshold(found);
        if self.poisoned {
            return;
        }
        // The frees are stream-ordered: they land at the synchronize, then the pages can go back.
        let _ = stream.synchronize();
        if found == 0 {
            self.pool.trim();
        }
    }
}

/// The shared `cuInit` + `cuDeviceGet` prologue of [`MemPool::device_current`] /
/// [`MemPool::device_default`]: the driver handle for logical device `ordinal`, or `None` on any
/// driver error.
fn device_handle(ordinal: i32) -> Option<sys::CUdevice> {
    // SAFETY: `cuInit` is idempotent; `dev` is a live out-pointer for `cuDeviceGet`.
    unsafe {
        if sys::cuInit(0) != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        let mut dev: sys::CUdevice = 0;
        (sys::cuDeviceGet(&mut dev, ordinal) == sys::CUresult::CUDA_SUCCESS).then_some(dev)
    }
}

/// Driver-level `(free, total)` bytes — what `nvidia-smi` reports, i.e. what a smaller card's VRAM
/// gate would actually see. `None` on any driver error.
///
/// **Requires a current context.** Called before candle builds one, `cuMemGetInfo_v2` returns
/// `(0, 0)`, which reads as a plausible measurement and is pure artifact — it silently reported a
/// 0 MiB per-process overhead in sc-16091's first draft. For a baseline taken before any CUDA use,
/// read `nvidia-smi` from outside the process instead (`testkit::used_mib`).
pub fn mem_info() -> Option<(u64, u64)> {
    let (mut free, mut total) = (0usize, 0usize);
    let ok = unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) == sys::CUresult::CUDA_SUCCESS };
    ok.then_some((free as u64, total as u64))
}

/// Reset logical device `ordinal`'s **default** pool `USED_MEM_HIGH` watermark so a later
/// [`cuda_mempool_used_high_bytes`] reads the peak of just the work since this call. Returns whether
/// the reset landed.
///
/// Retained at its original signature for the provider real-weight harnesses that already drive it
/// (`candle-gen-wan`'s `vram_probe` / `vae16_decode_sweep`, `candle-gen-svd`'s `real_weights_smoke`).
/// New code wanting RESERVED, the release threshold, or a non-default pool should use [`MemPool`].
pub fn reset_cuda_mempool_high_water(ordinal: i32) -> bool {
    MemPool::device_default(ordinal)
        .map(|pool| pool.set_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, 0))
        .unwrap_or(false)
}

/// Logical device `ordinal`'s **default** pool `USED_MEM_HIGH` watermark in bytes, or `None` on any
/// driver error. See [`reset_cuda_mempool_high_water`] for why this narrower pair still exists.
pub fn cuda_mempool_used_high_bytes(ordinal: i32) -> Option<u64> {
    MemPool::device_default(ordinal)?.used_high()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    /// Nested scopes keep freed blocks across a synchronize; the last one to drop restores the
    /// threshold and hands the memory back.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn retention_gpu_keeps_freed_memory_until_the_last_scope_drops() {
        const BYTES: usize = 256 << 20;
        let device = Device::new_cuda(0).unwrap();
        let pool = MemPool::device_current(0).unwrap();
        let cycle = || {
            drop(Tensor::zeros(BYTES, DType::U8, &device).unwrap());
            device.synchronize().unwrap();
            pool.reserved().unwrap()
        };
        let found = pool.release_threshold().unwrap();
        let before = cycle();
        // Freed but not yet handed back: the scope must not keep it.
        drop(Tensor::zeros(BYTES, DType::U8, &device).unwrap());
        let outer = retain(&device).expect("CUDA device");
        assert!(pool.reserved().unwrap() <= before);
        let inner = retain(&device).expect("CUDA device");
        assert!(cycle() >= before + BYTES as u64);
        drop(outer);
        assert_eq!(pool.release_threshold(), Some(u64::MAX));
        assert!(cycle() >= before + BYTES as u64);
        drop(inner);
        assert_eq!(pool.release_threshold(), Some(found));
        assert!(pool.reserved().unwrap() <= before);
        assert!(retain(&Device::Cpu).is_none());

        // The shared denoise seam opens the same scope and closes it on every outcome.
        crate::driver::with_pool_retained(&device, || {
            assert!(cycle() >= before + BYTES as u64);
            Ok(())
        })
        .unwrap();
        assert_eq!(pool.release_threshold(), Some(found));
        assert!(pool.reserved().unwrap() <= before);
        let poisoned = crate::driver::with_pool_retained(&device, || {
            Err::<(), _>(crate::CandleError::ProcessPoisoned("device lost".into()))
        });
        assert!(poisoned.is_err());
        assert_eq!(pool.release_threshold(), Some(found));
    }
}
