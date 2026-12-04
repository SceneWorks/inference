//! **Evidence only**: counts what this process gives the GPU, by standing in front of the three
//! Metal methods that hand work over. MLX has no such counter.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Duration;

use mlx_llm::decode::step_profile::GpuWork;

type Id = *mut c_void;
type Selector = *const c_void;

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size([usize; 3]);

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "objc")]
extern "C" {
    fn sel_registerName(name: *const c_char) -> Selector;
    fn object_getClass(object: Id) -> Id;
    fn class_getInstanceMethod(class: Id, selector: Selector) -> Id;
    fn method_setImplementation(method: Id, implementation: *mut c_void) -> *mut c_void;
    fn objc_retain(object: Id) -> Id;
    fn objc_release(object: Id);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
    fn objc_msgSend();
}

/// Send a message without arguments whose answer is a `T`.
///
/// # Safety
/// `object` must answer `name` with a `T`, which one register holds.
unsafe fn ask<T>(object: Id, name: &CStr) -> T {
    // SAFETY: every message is sent through this one entry point, cast to the method's own type.
    unsafe {
        let send: unsafe extern "C" fn(Id, Selector) -> T =
            std::mem::transmute(objc_msgSend as *const c_void);
        send(object, sel_registerName(name.as_ptr()))
    }
}

static DISPATCH_THREADS: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static DISPATCH_THREADGROUPS: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static COMMIT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

static KERNELS: AtomicU64 = AtomicU64::new(0);
static BUFFERS: Mutex<Buffers> = Mutex::new(Buffers {
    running: VecDeque::new(),
    committed: 0,
    busy: 0.0,
    last_end: 0.0,
});

struct Buffers {
    /// Retained command buffers whose GPU times have not been read, oldest first, as addresses.
    running: VecDeque<usize>,
    committed: u64,
    /// Seconds in which at least one of the others ran.
    busy: f64,
    last_end: f64,
}

impl Buffers {
    /// Read the times of the finished command buffers, or of all after waiting for them.
    fn collect(&mut self, wait: bool) {
        /// `MTLCommandBufferStatusCompleted`; the one above it is an error.
        const COMPLETED: usize = 4;
        while let Some(&buffer) = self.running.front() {
            let buffer = buffer as Id;
            // SAFETY: `commit` retained this command buffer, which answers all of these.
            unsafe {
                if wait {
                    ask::<()>(buffer, c"waitUntilCompleted");
                } else if ask::<usize>(buffer, c"status") < COMPLETED {
                    return;
                }
                let start: f64 = ask(buffer, c"GPUStartTime");
                let end: f64 = ask(buffer, c"GPUEndTime");
                self.busy += (end - start.max(self.last_end)).max(0.0);
                self.last_end = self.last_end.max(end);
                objc_release(buffer);
            }
            self.running.pop_front();
        }
    }
}

type Dispatch = unsafe extern "C" fn(Id, Selector, Size, Size);

unsafe extern "C" fn dispatch_threads(encoder: Id, selector: Selector, grid: Size, group: Size) {
    KERNELS.fetch_add(1, Relaxed);
    // SAFETY: `count` stored the implementation this one replaced.
    unsafe {
        let original: Dispatch = std::mem::transmute(DISPATCH_THREADS.load(Relaxed));
        original(encoder, selector, grid, group);
    }
}

unsafe extern "C" fn dispatch_threadgroups(
    encoder: Id,
    selector: Selector,
    grid: Size,
    group: Size,
) {
    KERNELS.fetch_add(1, Relaxed);
    // SAFETY: `count` stored the implementation this one replaced.
    unsafe {
        let original: Dispatch = std::mem::transmute(DISPATCH_THREADGROUPS.load(Relaxed));
        original(encoder, selector, grid, group);
    }
}

unsafe extern "C" fn commit(buffer: Id, selector: Selector) {
    // SAFETY: `buffer` is the command buffer being committed, and `count` stored the
    // implementation this one replaced.
    unsafe {
        let mut buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        buffers.collect(false);
        buffers.committed += 1;
        buffers.running.push_back(objc_retain(buffer) as usize);
        let original: unsafe extern "C" fn(Id, Selector) =
            std::mem::transmute(COMMIT.load(Relaxed));
        original(buffer, selector);
    }
}

/// Start counting, and return the bytes the GPU can keep resident at once. Call it once, before
/// another thread uses Metal.
pub fn count() -> Result<usize, String> {
    // SAFETY: the messages and their types are those of `MTLDevice`, `MTLCommandQueue` and
    // `MTLCommandBuffer`. Each replacement has the type of the method it replaces, and the original
    // is stored before any kernel runs.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            return Err("this Mac has no Metal device".into());
        }
        let queue: Id = ask(device, c"newCommandQueue");
        let buffer: Id = ask(queue, c"commandBuffer");
        let encoder: Id = ask(buffer, c"computeCommandEncoder");
        if encoder.is_null() {
            return Err("Metal made no compute encoder".into());
        }
        for (object, name, replacement, original) in [
            (
                encoder,
                c"dispatchThreads:threadsPerThreadgroup:",
                dispatch_threads as *mut c_void,
                &DISPATCH_THREADS,
            ),
            (
                encoder,
                c"dispatchThreadgroups:threadsPerThreadgroup:",
                dispatch_threadgroups as *mut c_void,
                &DISPATCH_THREADGROUPS,
            ),
            (buffer, c"commit", commit as *mut c_void, &COMMIT),
        ] {
            let method =
                class_getInstanceMethod(object_getClass(object), sel_registerName(name.as_ptr()));
            if method.is_null() {
                return Err(format!("Metal has no {name:?}"));
            }
            original.store(method_setImplementation(method, replacement), Relaxed);
        }
        ask::<()>(encoder, c"endEncoding");
        let resident = ask(device, c"recommendedMaxWorkingSetSize");
        objc_release(queue);
        objc_release(device);
        objc_autoreleasePoolPop(pool);
        Ok(resident)
    }
}

/// The work since [`count`]: a [`GpuCounter`](mlx_llm::decode::step_profile::GpuCounter).
pub fn work(wait: bool) -> GpuWork {
    let mut buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    buffers.collect(wait);
    GpuWork {
        kernels: KERNELS.load(Relaxed),
        command_buffers: buffers.committed,
        busy: Duration::from_secs_f64(buffers.busy),
    }
}
