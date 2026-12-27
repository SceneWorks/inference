//! Opt-in record of where a native Glimmer training proof computes in FP32.
//!
//! Section 4.2 of `crates/llm/testdata/glimmer/pass_rules_v3.md` names the
//! sites. An operator notes the dtype it actually observed. For a sum inside
//! one fused kernel it names the kernel and the dtype that kernel accumulates
//! in, and [`rms_probe`] lets a proof check such a kernel on synthetic values.
//! Nothing is recorded until a proof calls [`begin`] on its own thread.

use std::cell::RefCell;
use std::collections::BTreeMap;

pub const ROPE_COS: &str = "rope.cos";
pub const ROPE_SIN: &str = "rope.sin";
pub const NORM: &str = "norm";
pub const SCORES: &str = "attention.scores";
pub const PROBABILITIES: &str = "attention.probabilities";
pub const LORA_PRODUCT: &str = "lora.product";
pub const LORA_RESIDUAL: &str = "lora.residual";

/// Every record of one numerical proof.
#[derive(Debug, Default, PartialEq)]
pub struct Record {
    /// `(site, fused kernel, dtype)` with the number of observations.
    pub sites: BTreeMap<(&'static str, Option<&'static str>, String), u64>,
    /// Cosine then sine of every table, in the order of use, as little-endian FP32.
    pub rope: Vec<u8>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Record>> = const { RefCell::new(None) };
}

/// Start one record. Panics when a proof already records on this thread.
pub fn begin() {
    assert!(ACTIVE.replace(Some(Record::default())).is_none());
}

pub fn active() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

/// Note one operand. `dtype` is any spelling of the backend's dtype.
pub fn note(site: &'static str, kernel: Option<&'static str>, dtype: impl std::fmt::Debug) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(record) = slot {
            let dtype = match format!("{dtype:?}").trim_matches('"') {
                "F32" | "Float32" | "f32" => "f32".to_owned(),
                "BF16" | "Bfloat16" | "bf16" => "bf16".to_owned(),
                other => other.to_lowercase(),
            };
            *record.sites.entry((site, kernel, dtype)).or_default() += 1;
        }
    });
}

/// Note the tables a forward pass uses. `values` runs only during a record.
pub fn rope<E>(values: impl FnOnce() -> Result<[Vec<f32>; 2], E>) -> Result<(), E> {
    if active() {
        let tables = values()?;
        ACTIVE.with_borrow_mut(|slot| {
            let record = slot.as_mut().expect("the record is active");
            for table in tables {
                record
                    .rope
                    .extend(table.iter().flat_map(|x| x.to_le_bytes()));
            }
        });
    }
    Ok(())
}

/// Run a check that is not part of the proof. An active record keeps nothing of it.
pub fn unrecorded<T>(check: impl FnOnce() -> T) -> T {
    let record = ACTIVE.take();
    let value = check();
    ACTIVE.set(record);
    value
}

/// Stop and return the record. Panics when none is active.
pub fn finish() -> Record {
    ACTIVE.take().expect("no active math record")
}

const PEAK: f32 = 16.;
const REST: f32 = 0.8984375;

/// One row whose mean square needs FP32 accumulation. In BF16 the sum of a
/// block of eight absorbs the small squares, because the spacing at 256 is 2.
pub fn rms_probe(width: usize) -> Vec<f32> {
    assert_eq!(width % 8, 0);
    (0..width)
        .map(|i| if i % 8 == 0 { PEAK } else { REST })
        .collect()
}

/// Check the first BF16 output of an unscaled RMS norm over [`rms_probe`].
pub fn accumulates_f32(first: f32) -> bool {
    let expected = PEAK / ((PEAK * PEAK + 7. * REST * REST) / 8.).sqrt();
    // Half a BF16 spacing between 2 and 4, plus FP32 rounding. BF16 sums miss by two spacings.
    (first - expected).abs() <= 2f32.powi(-7) + 1e-5
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight reads per thread, then pairwise sums, like the Metal kernel.
    fn normalized(narrow: impl Fn(f32) -> f32) -> f32 {
        let row = rms_probe(6656);
        let mut sums: Vec<f32> = row
            .chunks(8)
            .map(|block| block.iter().fold(0., |sum, x| narrow(sum + narrow(x * x))))
            .collect();
        while sums.len() > 1 {
            sums = sums
                .chunks(2)
                .map(|pair| narrow(pair.iter().sum()))
                .collect();
        }
        row[0] / (sums[0] / row.len() as f32).sqrt()
    }

    fn bf16(x: f32) -> f32 {
        // Round to the nearest value with 16 stored bits, ties to even.
        let bits = x.to_bits();
        let (high, low) = (bits & 0xffff_0000, bits & 0xffff);
        let up = low > 0x8000 || low == 0x8000 && (high >> 16) & 1 == 1;
        f32::from_bits(if up { high + 0x1_0000 } else { high })
    }

    #[test]
    fn probe_separates_fp32_from_bf16_accumulation() {
        assert_eq!(bf16(REST), REST);
        assert!(accumulates_f32(bf16(normalized(|x| x))));
        assert!(!accumulates_f32(bf16(normalized(bf16))));
    }

    #[test]
    fn records_only_between_begin_and_finish() {
        note(NORM, None, "F32");
        rope(|| -> Result<_, ()> { panic!("read a table without a record") }).unwrap();
        begin();
        note(NORM, Some("kernel"), "Float32");
        note(NORM, Some("kernel"), "f32");
        note(SCORES, None, "BF16");
        rope(|| Ok::<_, ()>([vec![1.], vec![-2.]])).unwrap();
        let checked = unrecorded(|| {
            note(NORM, Some("kernel"), "f32");
            rope(|| -> Result<_, ()> { panic!("read a table of an unrecorded check") }).unwrap();
            active()
        });
        assert!(!checked && active());
        let record = finish();
        assert!(!active());
        assert_eq!(record.sites[&(NORM, Some("kernel"), "f32".into())], 2);
        assert_eq!(record.sites[&(SCORES, None, "bf16".into())], 1);
        assert_eq!(record.rope, [0, 0, 128, 63, 0, 0, 0, 192]);
    }
}
