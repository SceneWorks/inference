//! Why a plain BF16 step is slower with the row-independent kernels than it was with cuBLAS
//! (SW-7689). Both kinds of step alternate in one process, in runs of different lengths, with
//! and without the kept pool, and with and without a reading of the GPU after each step.
use super::*;

/// Decode steps of one request, and the steps in a row on one arithmetic in `visits`.
const STEPS: usize = 48;
const VISIT: usize = 6;
const ORDERS: [&str; 4] = ["alternate", "visits", "earlier", "present"];
const POOLS: [&str; 2] = ["kept", "released"];
const ROUNDS: usize = 4;

pub(super) fn selected(proof: &NativeProof) -> bool {
    proof.plan["kernel_probe"].get("orders").is_some()
}

pub(super) fn validate(proof: &NativeProof) {
    assert_eq!(
        proof.plan["kernel_probe"],
        json!({"steps":STEPS,"visit":VISIT,"orders":ORDERS,"pools":POOLS,"rounds":ROUNDS})
    );
}

/// The steps of a round that use the arithmetic before SW-7689. Odd rounds swap the two.
fn earlier_steps(order: &str, round: usize) -> Vec<bool> {
    (0..STEPS)
        .map(|step| match order {
            "alternate" => (step + round).is_multiple_of(2),
            "visits" => (step / VISIT + round).is_multiple_of(2),
            other => other == "earlier",
        })
        .collect()
}

/// The clocks, state and energy of the card, read through NVML.
#[cfg(feature = "cuda")]
struct Gauge {
    library: libloading::Library,
    card: *mut std::ffi::c_void,
}

#[cfg(feature = "cuda")]
impl Gauge {
    fn new(device: &Device) -> Self {
        use candle_core::cuda::cudarc::driver::sys;
        use std::ffi::{c_char, c_int, c_void};
        let Device::Cuda(cuda) = device else {
            panic!("expected CUDA")
        };
        let mut bus = [0 as c_char; 32];
        let name = if cfg!(windows) {
            "nvml.dll"
        } else {
            "libnvidia-ml.so.1"
        };
        let mut card = std::ptr::null_mut();
        // SAFETY: the driver installs this library, its symbols have these C signatures, the bus
        // id is written within its length and with its end, and `card` is a live out-pointer.
        let library = unsafe {
            sys::cuDeviceGetPCIBusId(
                bus.as_mut_ptr(),
                bus.len() as c_int,
                cuda.cuda_stream().context().cu_device(),
            )
            .result()
            .unwrap();
            let library = libloading::Library::new(name).unwrap();
            let init: libloading::Symbol<unsafe extern "C" fn() -> c_int> =
                library.get(b"nvmlInit_v2\0").unwrap();
            assert_eq!(init(), 0);
            let find: libloading::Symbol<
                unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
            > = library.get(b"nvmlDeviceGetHandleByPciBusId_v2\0").unwrap();
            assert_eq!(find(bus.as_ptr(), &mut card), 0);
            library
        };
        Self { library, card }
    }

    /// One value of the card, or `None` when the driver does not report it.
    ///
    /// # Safety
    ///
    /// `name` must be an NVML function that takes the card and writes one `T`.
    unsafe fn value<T: Default>(&self, name: &[u8]) -> Option<T> {
        type Read<T> = unsafe extern "C" fn(*mut std::ffi::c_void, *mut T) -> std::ffi::c_int;
        let read = self.library.get::<Read<T>>(name).ok()?;
        let mut value = T::default();
        (read(self.card, &mut value) == 0).then_some(value)
    }

    fn clock(&self, domain: u32) -> u32 {
        type Read = unsafe extern "C" fn(*mut std::ffi::c_void, u32, *mut u32) -> std::ffi::c_int;
        let mut mhz = 0;
        // SAFETY: NVML takes the card and a clock domain, and writes one unsigned integer.
        let code = unsafe {
            let read = self
                .library
                .get::<Read>(b"nvmlDeviceGetClockInfo\0")
                .unwrap();
            read(self.card, domain, &mut mhz)
        };
        assert_eq!(code, 0);
        mhz
    }

    fn read(&self) -> Value {
        // NVML_CLOCK_SM and NVML_CLOCK_MEM.
        let (compute, memory) = (self.clock(1), self.clock(2));
        // SAFETY: each function writes one value of the named type.
        unsafe {
            json!({"compute_mhz":compute,"memory_mhz":memory,
                "state":self.value::<u32>(b"nvmlDeviceGetPerformanceState\0"),
                "limits":self.value::<u64>(b"nvmlDeviceGetCurrentClocksEventReasons\0"),
                "energy_mj":self.value::<u64>(b"nvmlDeviceGetTotalEnergyConsumption\0")})
        }
    }
}

#[cfg(not(feature = "cuda"))]
struct Gauge;

#[cfg(not(feature = "cuda"))]
impl Gauge {
    fn new(device: &Device) -> Self {
        panic!("{device:?} has no clocks to read")
    }
    fn read(&self) -> Value {
        Value::Null
    }
}

pub(super) fn measure(proof: &NativeProof, provider: &LlamaProvider, device: &Device) -> Value {
    let gauge = std::rc::Rc::new(Gauge::new(device));
    let mut req = pool_price::asked(proof, "long_answer");
    req.max_new_tokens = 1 + STEPS as u32;
    let run = |order: &str, round: usize, pool: &str, read: bool| {
        provider.clear_prefix_cache();
        settled(device);
        let gauge = gauge.clone();
        let after = read.then(|| Box::new(move || gauge.read()) as Box<dyn Fn() -> Value>);
        let steps = earlier_steps(order, round);
        let run = || {
            glimmer_phases::capture_steps(device, steps, after, || generate(provider, &req, false))
        };
        let ((report, _), clock) = if pool == "released" {
            glimmer_phases::release_pool(run)
        } else {
            run()
        };
        assert_eq!(report["prefix_hit_tokens"], 0);
        (report, clock)
    };
    // Compile and warm both kinds of step.
    let prompt = run("alternate", 0, "kept", false).0["prompt_tokens"].clone();
    let arms: Vec<_> = ORDERS
        .into_iter()
        .flat_map(|order| POOLS.map(|pool| (order, pool)))
        .flat_map(|(order, pool)| [false, true].map(|read| (order, pool, read)))
        .collect();
    let mut runs = Vec::new();
    for round in 0..ROUNDS {
        // Each round starts at another arm, so that no arm always follows the same one early or late.
        for at in 0..arms.len() {
            let (order, pool, read) = arms[(at + round * 5) % arms.len()];
            let (report, clock) = run(order, round, pool, read);
            runs.push(json!({"round":round,"order":order,"pool":pool,"read":read,
                "token_ids":report["token_ids"],"clock":clock}));
        }
    }
    let result = json!({"prompt_tokens":prompt,"runs":runs});
    println!("GLIMMER_KERNEL_PROBE {result}");
    result
}

#[test]
fn glimmer_one_row_probe_orders_mix_the_two_kinds_of_step() {
    for round in 0..2 {
        let of = |order| earlier_steps(order, round);
        assert!(of("alternate").windows(2).all(|pair| pair[0] != pair[1]));
        assert_eq!(of("alternate")[0], round == 0);
        let visits = of("visits");
        for (index, visit) in visits.chunks(VISIT).enumerate() {
            assert_eq!(visit, [(index + round) % 2 == 0; VISIT]);
        }
        assert_eq!(of("earlier"), [true; STEPS]);
        assert_eq!(of("present"), [false; STEPS]);
    }
}
