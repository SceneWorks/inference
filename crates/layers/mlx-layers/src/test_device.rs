//! `SCENEWORKS_TEST_MLX_CPU=1` makes the CPU the default MLX device of a unit-test process, for runs
//! on a Mac whose GPU is in use. Without the variable nothing changes.
//!
//! `with_new_default_stream` is not enough: mlx-rs issues `try_index` and the operators on the
//! default device whatever the stream is. The default is global to the process and must not change
//! while tests run in parallel, so an initializer sets it before the first test. Tests that name a
//! GPU stream themselves still use the GPU, and a test of a Metal kernel stops at [`without_metal`].
//!
//! `mlx-llm` includes this file by path, because each test binary needs its own initializer.

#[cfg(target_vendor = "apple")]
#[used]
#[link_section = "__DATA,__mod_init_func"]
static CPU_DEFAULT: extern "C" fn() = {
    extern "C" fn choose() {
        if std::env::var_os("SCENEWORKS_TEST_MLX_CPU").is_some_and(|v| v == "1") {
            // A Metal job would pass without the tests that stop at `without_metal`.
            if std::env::var_os("GITHUB_ACTIONS").is_some() {
                eprintln!("SCENEWORKS_TEST_MLX_CPU=1 is for local runs: CI tests run on Metal");
                std::process::exit(1);
            }
            mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        }
    }
    choose
};

/// Whether the variable leaves this test no Metal device. A test of a Metal kernel then has nothing
/// to run: it says so here and returns.
pub(crate) fn without_metal() -> bool {
    let cpu = std::env::var_os("SCENEWORKS_TEST_MLX_CPU").is_some_and(|v| v == "1");
    if cpu {
        println!("skipped: SCENEWORKS_TEST_MLX_CPU=1 leaves no Metal device");
    }
    cpu
}

#[test]
fn the_variable_selects_the_default_device() {
    let cpu = std::env::var_os("SCENEWORKS_TEST_MLX_CPU").is_some_and(|v| v == "1");
    let kind = mlx_rs::Stream::default()
        .get_device()
        .and_then(|d| d.get_type())
        .unwrap();
    assert_eq!(matches!(kind, mlx_rs::DeviceType::Cpu), cpu);
}
