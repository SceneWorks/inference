//! The geometry of every custom Metal kernel launch (SW-F394).
//!
//! A launch names its kernel, inputs, grid and threadgroup through [`KernelLaunch::launch`]. A
//! threadgroup of more than [`MAX_THREADGROUP`] threads is refused there with the kernel's name;
//! MLX would refuse it only when the graph is evaluated, without saying which kernel it was. With
//! [`KERNEL_TRACE_ENV`] set to `1`, each launch geometry not seen before is also written to stderr
//! when the graph is built.

use mlx_rs::error::Exception;
use mlx_rs::fast::MetalKernelDispatch;
use mlx_rs::Array;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

/// Set to `1` to write each new launch geometry to stderr.
pub const KERNEL_TRACE_ENV: &str = "MLX_LLM_KERNEL_TRACE";

/// The most threads a threadgroup may have on any Apple GPU.
pub const MAX_THREADGROUP: i64 = 1024;

/// A custom-kernel dispatch whose geometry is checked and traced.
pub trait KernelLaunch: Sized {
    /// Set `grid` and `thread_group` for the launch of kernel `name` over `inputs`, or refuse a
    /// threadgroup of more than [`MAX_THREADGROUP`] threads.
    fn launch(
        self,
        name: &str,
        inputs: &[&Array],
        grid: [i32; 3],
        thread_group: [i32; 3],
    ) -> Result<Self, Exception>;
}

impl KernelLaunch for MetalKernelDispatch<'_> {
    fn launch(
        self,
        name: &str,
        inputs: &[&Array],
        grid: [i32; 3],
        thread_group: [i32; 3],
    ) -> Result<Self, Exception> {
        check_launch(name, inputs, grid, thread_group)?;
        let ([gx, gy, gz], [tx, ty, tz]) = (grid, thread_group);
        Ok(self.grid(gx, gy, gz).thread_group(tx, ty, tz))
    }
}

/// [`KernelLaunch::launch`]'s check and trace.
pub fn check_launch(
    name: &str,
    inputs: &[&Array],
    grid: [i32; 3],
    thread_group: [i32; 3],
) -> Result<(), Exception> {
    let threads: i64 = thread_group.iter().map(|&n| i64::from(n)).product();
    let line = || describe(name, inputs, grid, thread_group);
    if tracing()
        && SEEN
            .get_or_init(Mutex::default)
            .lock()
            .is_ok_and(|mut seen| seen.insert(line()))
    {
        eprintln!("mlx kernel launch: {}", line());
    }
    if threads > MAX_THREADGROUP {
        return Err(Exception::custom(format!(
            "{}: a threadgroup of {threads} threads is more than {MAX_THREADGROUP}",
            line()
        )));
    }
    Ok(())
}

static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn tracing() -> bool {
    static TRACING: OnceLock<bool> = OnceLock::new();
    *TRACING.get_or_init(|| std::env::var(KERNEL_TRACE_ENV).is_ok_and(|v| v.trim() == "1"))
}

fn describe(name: &str, inputs: &[&Array], grid: [i32; 3], thread_group: [i32; 3]) -> String {
    let inputs: Vec<String> = inputs
        .iter()
        .map(|a| format!("{:?} {:?}", a.shape(), a.dtype()))
        .collect();
    format!(
        "{name} grid={grid:?} threadgroup={thread_group:?} inputs=[{}]",
        inputs.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_threadgroup_over_the_limit_is_refused_with_the_kernel_name_and_geometry() {
        let x = Array::from_slice(&[0.0f32; 6], &[2, 3]);
        let error = check_launch("too_wide", &[&x], [32, 1935, 1], [32, 1935, 1]).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("too_wide"), "{text}");
        assert!(
            text.contains("grid=[32, 1935, 1] threadgroup=[32, 1935, 1]"),
            "{text}"
        );
        assert!(text.contains("[2, 3] Float32"), "{text}");
        assert!(text.contains("61920 threads"), "{text}");
    }

    #[test]
    fn a_threadgroup_at_the_limit_is_launched() {
        let x = Array::from_slice(&[0.0f32; 4], &[4]);
        check_launch("at_limit", &[&x], [61920, 1, 1], [1024, 1, 1]).unwrap();
        check_launch("two_dimensional", &[], [32, 1935, 1], [32, 32, 1]).unwrap();
        assert!(check_launch("over", &[], [32, 33, 1], [32, 33, 1]).is_err());
    }
}
