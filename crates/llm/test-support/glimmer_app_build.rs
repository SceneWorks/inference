//! What a native MLX Glimmer proof says about its own build, and the refusal of a build other than
//! the app's: optimized, for macOS 26.2, with MLX's accelerator kernels on an M5 or later.
//! `scripts/ci/glimmer_app_build.py` reads the printed record again from the retained log.
#![allow(dead_code)] // The kernel tests and the memory capture use only the record.
use serde_json::{json, Value};

pub const MARKER: &str = "GLIMMER_APP_BUILD";
pub const OLDER_MARKER: &str = "GLIMMER_OLDER_MAC";
/// Set only in the processes that [`on_every_kernel_path`] starts.
const OLDER: &str = "GLIMMER_OLDER_MAC_PROCESS";
/// MLX reads its GPU generation and size here. The accelerator kernels need generation 17.
const ARCHITECTURE: &str = "MLX_METAL_GPU_ARCH";
/// Set only by a request for the whole model with the kernels of an older Mac.
const FULL_MODEL: &str = "GLIMMER_OLDER_MAC_MODEL";
/// The only architecture such a request may name, and the only proofs it may run.
const FULL_MODEL_ARCHITECTURE: &str = "applegpu_g16s";
const FULL_MODEL_PROOFS: [&str; 3] = [
    "provider::glimmer_proof::bf16_native_reference_and_generation",
    "provider::glimmer_proof::glimmer_packed_native_provider",
    "provider::glimmer_draft_proof::paired_peft",
];
/// MLX picks kernels by these names. Generations 13 and 14 take other affine products than 15 and
/// later, and a base or Pro chip (`g`) takes other matrix block sizes than a Max (`s`).
const IMITATED: [(&str, &str); 3] = [
    ("applegpu_g16s", "an M4 Max"),
    ("applegpu_g13s", "an M1 Max"),
    ("applegpu_g16g", "a base M4"),
];
const TF32: &str = "MLX_ENABLE_TF32";

/// MLX's own answer in this process, not what the build intended.
fn accelerator() -> bool {
    unsafe extern "C" {
        #[link_name = "_ZN3mlx4core5metal16is_nax_availableEv"]
        fn is_nax_available() -> bool;
    }
    // Creates the Metal device, so that the C++ call below cannot throw.
    let one = mlx_rs::Array::from_slice(&[1f32], &[1]);
    one.abs_device(mlx_rs::Stream::gpu())
        .and_then(|x| x.eval())
        .expect("MLX has a Metal device");
    // SAFETY: a predicate without arguments over the device created above.
    unsafe { is_nax_available() }
}

fn chip() -> String {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .expect("sysctl runs");
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

/// Whether this chip has the accelerator: `Apple M5` and later.
pub fn has_accelerator(chip: &str) -> bool {
    chip.strip_prefix("Apple M")
        .and_then(|rest| rest.split(' ').next()?.parse::<u32>().ok())
        .is_some_and(|generation| generation >= 5)
}

/// What a forced architecture proves, in the record itself.
fn imitates(architecture: &str) -> Option<String> {
    let (_, chip) = IMITATED.iter().find(|(name, _)| *name == architecture)?;
    Some(format!("the kernels of {chip}, not run on one"))
}

pub fn record() -> Value {
    build(accelerator())
}

fn build(nax_available: bool) -> Value {
    let architecture = std::env::var(ARCHITECTURE).ok();
    json!({
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "deployment_target": option_env!("MACOSX_DEPLOYMENT_TARGET"),
        "chip": chip(),
        "nax_available": nax_available,
        "imitates": architecture.as_deref().and_then(imitates),
        "metal_architecture": architecture,
        "enable_tf32": std::env::var(TF32).ok(),
    })
}

/// Why `record` is not the app's build on its chip.
pub fn refusal(record: &Value) -> Option<String> {
    refusal_for(record, None)
}

/// The same for a process that was told to take the kernels of `architecture`.
pub fn refusal_for(record: &Value, architecture: Option<&str>) -> Option<String> {
    let chip = record["chip"].as_str().unwrap_or_default();
    let imitates = architecture.and_then(imitates);
    let known = architecture.is_none() || imitates.is_some();
    let app = json!({
        "profile": "release",
        "deployment_target": "26.2",
        "chip": chip,
        "nax_available": architecture.is_none() && has_accelerator(chip),
        "metal_architecture": architecture,
        "imitates": imitates,
        "enable_tf32": null,
    });
    (!known || chip.is_empty() || *record != app)
        .then(|| format!("not the app's build: {record}, expected {app}"))
}

fn check(marker: &str, architecture: Option<&str>) -> Value {
    let record = record();
    if let Some(reason) = refusal_for(&record, architecture) {
        panic!("{reason}");
    }
    println!("\n{marker} {record}");
    record
}

/// Refuse to prove anything in another build. Prints the record for the receipt.
pub fn require() -> Value {
    check(MARKER, None)
}

/// A process of [`on_every_kernel_path`] that imitates an older Mac. It proves no model.
pub fn is_older_process() -> bool {
    std::env::var_os(OLDER).is_some()
}

/// Run `checks` in this process, then again in one process of the same binary for each imitated
/// older Mac, where MLX's accelerator is off. `fqn` is the running test. Returns false in those
/// processes, which must do nothing else. A request for the whole model with older kernels has them
/// in this process already, so it starts no other.
pub fn on_every_kernel_path(fqn: &str, checks: impl FnOnce()) -> bool {
    if is_older_process() {
        let architecture = std::env::var(ARCHITECTURE).unwrap();
        checks();
        check(OLDER_MARKER, Some(&architecture));
        return false;
    }
    if let Ok(architecture) = std::env::var(FULL_MODEL) {
        assert_eq!(architecture, FULL_MODEL_ARCHITECTURE);
        assert!(FULL_MODEL_PROOFS.contains(&fqn), "{fqn} has no such run");
        check(MARKER, Some(&architecture));
        checks();
        return true;
    }
    require();
    checks();
    mlx_rs::memory::clear_cache();
    for (architecture, chip) in IMITATED {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                fqn,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(OLDER, "1")
            .env(ARCHITECTURE, architecture)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        // Only on the branch of the prompt attention probe, whose numbers are its result.
        for line in text.lines().filter(|l| l.starts_with("glimmer attention")) {
            println!("{line}");
        }
        let mut found = text.lines().filter(|l| l.starts_with(OLDER_MARKER));
        match (out.status.success(), found.next(), found.next()) {
            (true, Some(line), None) => println!("\n{line}"),
            _ => panic!(
                "the kernels of {chip} failed their checks: {text}\n{}",
                String::from_utf8_lossy(&out.stderr)
            ),
        }
    }
    true
}

/// No device: this build must be refused exactly when it is not the app's.
#[test]
fn this_build_is_the_apps_only_when_optimized_for_26_2() {
    let app = !cfg!(debug_assertions) && option_env!("MACOSX_DEPLOYMENT_TARGET") == Some("26.2");
    let chip = chip();
    assert_eq!(refusal(&build(has_accelerator(&chip))).is_none(), app);
    assert!(refusal(&build(!has_accelerator(&chip))).is_some());
}
