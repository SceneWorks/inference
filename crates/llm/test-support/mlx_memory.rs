//! What this process holds on a Mac while it loads a model and answers requests, part by part.
//!
//! The process's footprint is what macOS charges it: its Metal buffers and its heap, without the pages
//! of mapped files. It is more than what MLX's arrays hold, which is `mlx_active`, by the freed buffers MLX
//! keeps for reuse, which are `mlx_cache`, by buffers MLX has given back and the Metal driver has not
//! released yet, and by what is on the heap.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mlx_rs::memory;
use serde_json::{json, Value};

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    /// Starts the interval anew of which `rusage_info_v4` has the highest footprint.
    fn proc_reset_footprint_interval(pid: i32) -> i32;
}

/// The footprint now, and the highest since the interval began.
fn footprint() -> (u64, u64) {
    let mut info = [0u64; 64];
    // SAFETY: `info` outlives the call and is larger than `rusage_info_v4`, flavor 4, whose words 9 and
    // 35 are `ri_phys_footprint` and `ri_interval_max_phys_footprint`.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 4, info.as_mut_ptr()) };
    assert_eq!(status, 0, "macOS did not say what this process holds");
    (info[9], info[35])
}

/// What the process holds at one moment.
#[derive(Clone, Copy, Default)]
pub struct Reading {
    pub footprint: u64,
    mlx_active: u64,
    mlx_cache: u64,
}

impl Reading {
    pub fn now() -> Self {
        Self {
            footprint: footprint().0,
            mlx_active: memory::get_active_memory() as u64,
            mlx_cache: memory::get_cache_memory() as u64,
        }
    }

    /// Once the driver has released what MLX gave back, which takes it up to 1.25 s, or after five seconds.
    pub fn settled() -> Self {
        let started = Instant::now();
        let mut last = Self::now();
        loop {
            std::thread::sleep(Duration::from_millis(300));
            let now = Self::now();
            if last.footprint.abs_diff(now.footprint) < 32 << 20
                || started.elapsed() > Duration::from_secs(5)
            {
                return now;
            }
            last = now;
        }
    }

    pub fn to_json(self) -> Value {
        json!({
            "footprint_bytes": self.footprint,
            "mlx_active_bytes": self.mlx_active,
            "mlx_cache_bytes": self.mlx_cache,
        })
    }
}

/// The most the process held during a part. The footprint and MLX's active memory are exact. The cache,
/// and what the footprint was made of at its highest, are from samples [`SAMPLES_EVERY`].
#[derive(Clone, Copy, Default)]
struct Peak {
    footprint: u64,
    mlx_active: u64,
    mlx_cache: u64,
    highest_sample: Reading,
}

impl Peak {
    fn sample(&mut self) {
        let now = Reading::now();
        self.mlx_cache = self.mlx_cache.max(now.mlx_cache);
        if now.footprint > self.highest_sample.footprint {
            self.highest_sample = now;
        }
    }

    fn join(&mut self, other: Self) {
        self.footprint = self.footprint.max(other.footprint);
        self.mlx_active = self.mlx_active.max(other.mlx_active);
        self.mlx_cache = self.mlx_cache.max(other.mlx_cache);
        if other.highest_sample.footprint > self.highest_sample.footprint {
            self.highest_sample = other.highest_sample;
        }
    }
}

const SAMPLES_EVERY: Duration = Duration::from_millis(5);

struct Parts {
    /// The part that runs.
    running: Option<(&'static str, Peak)>,
    ended: Vec<(&'static str, Peak)>,
}

static PARTS: Mutex<Parts> = Mutex::new(Parts {
    running: None,
    ended: Vec::new(),
});

fn parts() -> MutexGuard<'static, Parts> {
    PARTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Parts {
    fn end(&mut self) {
        let Some((name, mut peak)) = self.running.take() else {
            return;
        };
        peak.sample();
        peak.footprint = footprint().1;
        peak.mlx_active = peak.mlx_active.max(memory::get_peak_memory() as u64);
        match self.ended.iter_mut().find(|(ended, _)| *ended == name) {
            Some((_, ended)) => ended.join(peak),
            None => self.ended.push((name, peak)),
        }
    }
}

/// The part `name` begins, and the one that ran ends. One that was there before goes on.
pub fn begin(name: &'static str) {
    static SAMPLER: std::sync::Once = std::sync::Once::new();
    let mut parts = parts();
    parts.end();
    memory::reset_peak_memory();
    // SAFETY: it takes the id of this process and touches no memory of it.
    let status = unsafe { proc_reset_footprint_interval(std::process::id() as i32) };
    assert_eq!(status, 0, "macOS did not start a new interval");
    // MLX's own peak starts at 0 and counts from the next allocation on.
    let peak = Peak {
        mlx_active: memory::get_active_memory() as u64,
        ..Peak::default()
    };
    parts.running = Some((name, peak));
    SAMPLER.call_once(|| {
        std::thread::spawn(|| loop {
            if let Some((_, peak)) = &mut self::parts().running {
                peak.sample();
            }
            std::thread::sleep(SAMPLES_EVERY);
        });
    });
}

/// The parts since the last call, in the order in which they began, and the highest active memory of MLX in them.
pub fn end() -> (Value, u64) {
    let mut parts = parts();
    parts.end();
    let ended = std::mem::take(&mut parts.ended);
    let highest = ended.iter().map(|(_, peak)| peak.mlx_active).max();
    let rows: Vec<Value> = ended
        .iter()
        .map(|(name, peak)| {
            json!({
                "part": name,
                "footprint_peak_bytes": peak.footprint,
                "mlx_active_peak_bytes": peak.mlx_active,
                "mlx_cache_peak_bytes": peak.mlx_cache,
                "highest_sample": peak.highest_sample.to_json(),
            })
        })
        .collect();
    (json!(rows), highest.unwrap_or(0))
}

/// What Metal says about this Mac: its memory, and how much of it the GPU should work with at a time.
pub fn metal_device() -> Result<Value, String> {
    let size = |key: &std::ffi::CStr| {
        let mut value = 0usize;
        // SAFETY: the device and the information are freed here, `value` is a valid output, and the key is
        // NUL-terminated.
        let status = unsafe {
            let device = mlx_sys::mlx_device_new_type(mlx_sys::mlx_device_type__MLX_GPU, 0);
            let mut info = mlx_sys::mlx_device_info_new();
            let mut status = mlx_sys::mlx_device_info_get(&mut info, device);
            if status == 0 {
                status = mlx_sys::mlx_device_info_get_size(&mut value, info, key.as_ptr());
            }
            mlx_sys::mlx_device_info_free(info);
            mlx_sys::mlx_device_free(device);
            status
        };
        match status {
            0 => Ok(value),
            _ => Err(format!("MLX does not know the GPU's {key:?}")),
        }
    };
    Ok(json!({
        "memory_bytes": size(c"memory_size")?,
        "recommended_working_set_bytes": size(c"max_recommended_working_set_size")?,
    }))
}
