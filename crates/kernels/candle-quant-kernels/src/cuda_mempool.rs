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

use crate::pool_retention::{self, usable_bytes, Open, OpenOrdered, Ordered, Pool, Retention};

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

    /// Whether the pool reuses freed memory as soon as the GPU has passed the free. The driver
    /// attribute is one `int`, the low half of the value on the little-endian hosts of CUDA.
    pub fn opportunistic_reuse(&self) -> Option<bool> {
        self.attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC)
            .map(|on| on != 0)
    }

    /// Set [`opportunistic_reuse`](Self::opportunistic_reuse). Returns whether the write landed.
    /// Prefer [`reuse_in_order`], which restores it.
    pub fn set_opportunistic_reuse(&self, on: bool) -> bool {
        self.set_attr(
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC,
            on.into(),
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

/// The open [`retain`] scopes of every device. The media and language model crates share them, so
/// overlapping scopes of both count as one.
static RETAINING: Open = Open::new(std::collections::BTreeMap::new());
/// The open [`reuse_in_order`] scopes of every device.
static ORDERED: OpenOrdered = OpenOrdered::new(std::collections::BTreeMap::new());

struct DevicePool {
    device: candle_core::CudaDevice,
    pool: MemPool,
}

impl Pool for DevicePool {
    fn device(&self) -> usize {
        self.device.cuda_stream().context().ordinal()
    }
    fn threshold(&self) -> Option<u64> {
        self.pool.release_threshold()
    }
    fn set_threshold(&self, bytes: u64) -> bool {
        // The last scope can end on another thread than it began on.
        let _ = self.device.cuda_stream().context().bind_to_thread();
        self.pool.set_release_threshold(bytes)
    }
    fn synchronize(&self) -> bool {
        self.device.cuda_stream().synchronize().is_ok()
    }
    fn trim(&self) -> bool {
        self.pool.trim()
    }
    fn opportunistic(&self) -> Option<bool> {
        self.pool.opportunistic_reuse()
    }
    fn set_opportunistic(&self, on: bool) -> bool {
        // As in `set_threshold`.
        let _ = self.device.cuda_stream().context().bind_to_thread();
        self.pool.set_opportunistic_reuse(on)
    }
}

impl DevicePool {
    fn current(device: &candle_core::Device) -> Option<Self> {
        let candle_core::Device::Cuda(device) = device else {
            return None;
        };
        let context = device.cuda_stream().context().clone();
        context.bind_to_thread().ok()?;
        let pool = MemPool::device_current(i32::try_from(context.ordinal()).ok()?)?;
        let device = device.clone();
        Some(Self { device, pool })
    }
}

/// A scope in which the device's pool keeps freed memory across synchronizations ([`retain`]).
#[must_use = "the pool returns to releasing on every synchronize when this drops"]
pub struct PoolRetention(Retention<DevicePool>);

impl PoolRetention {
    /// End the scope after a poison error: the threshold is restored, but nothing waits on the
    /// device (`PIPE-15`).
    pub fn abandon(self) {
        self.0.abandon();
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
/// Every scope waits for its own stream when it drops. The last one then restores the threshold that
/// the first one found and trims the pool, so whatever runs next (a decoder, an admission check,
/// another process) sees the memory come back.
///
/// `None` (nothing changes) off CUDA or when the driver refuses the attribute.
pub fn retain(device: &candle_core::Device) -> Option<PoolRetention> {
    Retention::begin(DevicePool::current(device)?, &RETAINING).map(PoolRetention)
}

/// A scope in which the device's pool does not reuse memory opportunistically ([`reuse_in_order`]).
#[must_use = "opportunistic reuse is on again when this drops"]
pub struct ReuseInOrder(#[allow(dead_code)] Ordered<DevicePool>);

/// Turn off the opportunistic reuse of `device`'s current pool until the returned scope drops.
///
/// With it, an allocation can take memory whose free the GPU has already passed, so the layout of the
/// pool, and with it the pool's peak, depends on how far the GPU is behind the host. NVIDIA names it
/// as a source of variation between runs ("Stream-Ordered Memory Allocation" in the CUDA Programming
/// Guide).
///
/// The setting belongs to the pool, which every model of the process shares. While a scope is open a
/// stream still reuses its own freed memory, but takes that of another stream only after a device
/// wait, along an event, or when the driver has no more memory to give. The last scope restores what
/// the first one found.
///
/// `None` (nothing changes) off CUDA or when the driver refuses the attribute.
pub fn reuse_in_order(device: &candle_core::Device) -> Option<ReuseInOrder> {
    Ordered::begin(DevicePool::current(device)?, &ORDERED).map(ReuseInOrder)
}

/// Wait for `device`'s stream and hand the idle memory of its current pool back to the driver.
/// Tensors that stay for long, as a model's weights do, would otherwise land between memory that
/// earlier work freed, and the pool could not return that memory while they live. `false` off CUDA
/// and when the driver refuses. It does not wait for other streams, which may be capturing a graph.
pub fn release_idle(device: &candle_core::Device) -> bool {
    let candle_core::Device::Cuda(device) = device else {
        return false;
    };
    let context = device.cuda_stream().context().clone();
    if context.bind_to_thread().is_err() {
        return false;
    }
    let Some(pool) = i32::try_from(context.ordinal())
        .ok()
        .and_then(MemPool::device_current)
    else {
        return false;
    };
    let device = device.clone();
    pool_retention::release_idle(&DevicePool { device, pool })
}

/// A pool of its own for tensors that outlive the work that makes them. It is never the current pool
/// of the device.
///
/// A pool can give a block of 32 MiB back only when nothing in it is in use. Among the temporary
/// memory of the current pool such tensors would hold blocks that are mostly idle. Here they hold
/// their own, and [`Self::release`] gives back those whose tensors are gone. [`device_memory`] does
/// not count what is idle here, since no other allocation can have it.
pub struct LastingPool {
    pool: MemPool,
    /// Keeps the context alive for as long as the pool.
    device: candle_core::CudaDevice,
}

// SAFETY: the handle is a name for the driver, whose functions every thread may call, and it stays
// inside of this type.
unsafe impl Send for LastingPool {}
// SAFETY: as above.
unsafe impl Sync for LastingPool {}

/// The counters of a [`LastingPool`]. `reserved` is what the driver gave it, `used` what of that is
/// in tensors, and the others are the peaks since [`LastingPool::reset_high_water`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LastingBytes {
    pub used: u64,
    pub used_high: u64,
    pub reserved: u64,
    pub reserved_high: u64,
}

impl LastingPool {
    /// `None` off CUDA and when the driver refuses the pool.
    pub fn open(device: &candle_core::Device) -> Option<Self> {
        let candle_core::Device::Cuda(device) = device else {
            return None;
        };
        let context = device.cuda_stream().context().clone();
        context.bind_to_thread().ok()?;
        if !context.has_async_alloc() {
            return None;
        }
        let mut pool = std::ptr::null_mut();
        // SAFETY: the driver asks for zeroed properties, and a `maxSize` of 0 is its own limit.
        // `pool` is a live out-pointer.
        let created = unsafe {
            let mut properties: sys::CUmemPoolProps = std::mem::zeroed();
            properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            properties.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
            properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            properties.location.id = context.cu_device();
            sys::cuMemPoolCreate(&mut pool, &properties)
        };
        (created == sys::CUresult::CUDA_SUCCESS).then(|| Self {
            pool: MemPool(pool),
            device: device.clone(),
        })
    }

    /// What the pool holds. `None` on any driver error.
    pub fn bytes(&self) -> Option<LastingBytes> {
        Some(LastingBytes {
            used: self.pool.used()?,
            used_high: self.pool.used_high()?,
            reserved: self.pool.reserved()?,
            reserved_high: self.pool.reserved_high()?,
        })
    }

    /// Start new peaks. `false` on any driver error.
    pub fn reset_high_water(&self) -> bool {
        self.pool.reset_high_water()
    }

    /// Wait for the device, so that what was freed is free, and give every block without a tensor
    /// back to the driver. `false` on any driver error.
    pub fn release(&self) -> bool {
        let stream = self.device.cuda_stream();
        stream.context().bind_to_thread().is_ok()
            && stream.synchronize().is_ok()
            && self.pool.trim()
    }

    /// A tensor of zeros on `device`, or `None` if it is not the device of the pool, if the pool has
    /// no kernel type for `dtype`, or if the driver has no memory left.
    pub fn zeros(
        &self,
        dims: &[usize],
        dtype: candle_core::DType,
        device: &candle_core::Device,
    ) -> Option<candle_core::Tensor> {
        use candle_core::DType;
        if !device.same_device(&candle_core::Device::Cuda(self.device.clone())) {
            return None;
        }
        match dtype {
            DType::U8 => self.zeros_of::<u8>(dims),
            DType::U32 => self.zeros_of::<u32>(dims),
            DType::BF16 => self.zeros_of::<half::bf16>(dims),
            DType::F16 => self.zeros_of::<half::f16>(dims),
            DType::F32 => self.zeros_of::<f32>(dims),
            _ => None,
        }
    }

    fn zeros_of<T>(&self, dims: &[usize]) -> Option<candle_core::Tensor>
    where
        T: candle_core::cuda_backend::CudaDType
            + candle_core::cuda::cudarc::driver::DeviceRepr
            + candle_core::cuda::cudarc::driver::ValidAsZeroBits,
    {
        use candle_core::cuda::cudarc::driver::result::mem_pool;
        let elements: usize = dims.iter().product();
        if elements == 0 {
            return None;
        }
        let stream = self.device.cuda_stream();
        stream.context().bind_to_thread().ok()?;
        let bytes = elements * std::mem::size_of::<T>();
        // SAFETY: the pool and the stream are live, and the memory has room for the elements. The
        // slice frees it with `cuMemFreeAsync`, as it frees memory of the current pool, and that
        // finds the pool of the address. The zeros are written before anything reads.
        let slice = unsafe {
            let address = mem_pool::alloc_async(self.pool.0, bytes, stream.cu_stream()).ok()?;
            let mut slice = stream.upgrade_device_ptr::<T>(address, elements);
            stream.memset_zeros(&mut slice).ok()?;
            slice
        };
        let storage = candle_core::CudaStorage::wrap_cuda_slice(slice, self.device.clone());
        Some(candle_core::Tensor::from_storage(
            candle_core::Storage::Cuda(storage),
            dims,
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }
}

impl Drop for LastingPool {
    /// Tensors may still live in the pool. The driver then releases it with the last of them. The
    /// memory of the others is back when this returns.
    fn drop(&mut self) {
        self.release();
        // SAFETY: the pool was created by `open`, nothing allocates from it any more, and it is not
        // the current pool.
        unsafe { sys::cuMemPoolDestroy(self.pool.0) };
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

/// A device's memory as this process can use it ([`device_memory`]).
#[derive(Clone, Copy, Debug)]
pub struct DeviceMemory {
    /// What the driver reports as free. It leaves out everything the pool holds.
    pub driver_free: u64,
    pub total: u64,
    /// The bytes that the pool holds and those of them in use, when candle allocates from it.
    pub pool: Option<(u64, u64)>,
    /// The bytes a new allocation can have: driver-free memory and the idle part of the pool. Zero
    /// when the counters contradict each other.
    pub usable: u64,
}

/// Read what this process can still allocate on `device`, or `None` off CUDA and on a driver
/// error. A check of free memory must use this and not the driver's free bytes: a [`retain`] scope
/// of any model keeps freed memory in the pool, where every later allocation can reuse it.
///
/// Nothing waits here. Memory freed on this stream but not yet waited for already counts as idle.
pub fn device_memory(device: &candle_core::Device) -> Option<DeviceMemory> {
    let candle_core::Device::Cuda(device) = device else {
        return None;
    };
    let context = device.cuda_stream().context().clone();
    context.bind_to_thread().ok()?;
    let (driver_free, total) = mem_info()?;
    let pool = if context.has_async_alloc() {
        let pool = MemPool::device_current(i32::try_from(context.ordinal()).ok()?)?;
        Some((pool.reserved()?, pool.used()?))
    } else {
        None
    };
    Some(DeviceMemory {
        driver_free,
        total,
        pool,
        usable: usable_bytes(driver_free, total, pool).unwrap_or(0),
    })
}

/// Reset logical device `ordinal`'s **default** pool `USED_MEM_HIGH` watermark so a later
/// [`cuda_mempool_used_high_bytes`] reads the peak of just the work since this call. Returns whether
/// the reset landed.
///
/// Retained at its original signature for the provider real-weight harnesses that already drive it
/// (`candle-gen-wan`'s `vram_probe` / `vae16_decode_sweep`).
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
