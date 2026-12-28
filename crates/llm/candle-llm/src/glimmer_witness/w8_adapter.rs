//! Guarded window-only comparison of PEFT factor layout and row schedule.
//! The stock pass supplies only operands. Every alternative checks its live
//! input and rounded base bit-for-bit before joining adjacent rows.
use candle_core::{DType, Tensor};
use core_llm::adapter::glimmer::Projection;
use half::bf16;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub(crate) const ARMS: [&str; 4] = ["stock", "view", "scheduled", "scheduled-view"];
const CHUNKS: [usize; 16] = [
    256, 256, 256, 256, 256, 256, 256, 256, 256, 57, 1, 1, 1, 1, 1, 1,
];
const TOKENS: usize = 2367;
const PREDICTORS: usize = 7;
const TILE: usize = 1024;

struct Probe {
    arm: &'static str,
    folder: PathBuf,
    calls: usize,
    stock_l51: [usize; 5],
    outputs: [Sha256; 3],
    recorded: bool,
}
thread_local! {static ACTIVE:RefCell<Option<Probe>>=const {RefCell::new(None)};}

fn bytes(t: &Tensor) -> Vec<u8> {
    assert!(t.device().is_cuda());
    match t.dtype() {
        DType::BF16 => t
            .flatten_all()
            .unwrap()
            .to_vec1::<bf16>()
            .unwrap()
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        DType::F32 => t
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        _ => panic!("unexpected operand"),
    }
}

fn append(path: &Path, start: usize, data: &[u8]) {
    let mut f = OpenOptions::new()
        .create_new(start == 0)
        .append(true)
        .open(path)
        .unwrap();
    assert_eq!(f.metadata().unwrap().len(), start as u64);
    f.write_all(data).unwrap();
}

fn read(path: &Path, start: usize, len: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    f.seek(SeekFrom::Start(start as u64)).unwrap();
    let mut buffer = vec![0; len];
    f.read_exact(&mut buffer).unwrap();
    buffer
}

pub(crate) fn run(folder: &Path, arm: &'static str, forward: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    assert!(arm == "plain" || ARMS.contains(&arm));
    assert!(ACTIVE
        .replace(Some(Probe {
            arm,
            folder: folder.into(),
            calls: 0,
            stock_l51: [0; 5],
            recorded: false,
            outputs: Default::default()
        }))
        .is_none());
    let _reset = Reset;
    forward();
    let t = ACTIVE.take().unwrap();
    assert!(t.recorded);
    if arm == "plain" {
        assert_eq!(t.calls, 0);
        return;
    }
    assert_eq!(t.calls, CHUNKS.len() * 3);
    assert_eq!(t.stock_l51, [CHUNKS.len(); 5]);
    for (site, hash) in ["q", "k", "gate"].into_iter().zip(t.outputs) {
        append(
            &folder.join(format!("{arm}.{site}.sha256")),
            0,
            &hash.finalize(),
        );
    }
}

pub(crate) fn record(name: &str, logits: &[f32], taps: [usize; 5], hidden: &[Vec<f32>; 5]) -> bool {
    ACTIVE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return false };
        assert_eq!(name, "window");
        assert!(!t.recorded);
        let write = |label: &str, width: usize, values: &[f32]| {
            assert_eq!(values.len(), PREDICTORS * width);
            let data = values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            append(
                &t.folder.join(format!("{}.{}.f32le", t.arm, label)),
                0,
                &data,
            );
        };
        write("logits", 202048, logits);
        for (tap, row) in taps.into_iter().zip(hidden) {
            write(&format!("tap{tap}"), 6656, row);
        }
        t.recorded = true;
        true
    })
}

// L0 q, k and the attention gate all project the pre-attention RMS output.
// The later layers and all non-probe requests keep the actual provider result.
pub(crate) fn observe(
    (layer, site): (usize, Projection),
    x: &Tensor,
    base: &Tensor,
    factors: (&Tensor, &Tensor, f64),
    stock: Tensor,
    residual: &Tensor,
) -> Tensor {
    ACTIVE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return stock };
        assert_ne!(t.arm, "plain");
        if layer != 0 {
            assert_eq!(layer, 51);
            let index = match site {
                Projection::SelfAttnVProj => 0,
                Projection::SelfAttnOProj => 1,
                Projection::MlpGateProj => 2,
                Projection::MlpUpProj => 3,
                Projection::MlpDownProj => 4,
                _ => panic!("foreign L51 PEFT site"),
            };
            t.stock_l51[index] += 1;
            return stock;
        }
        let (key, index, width) = match site {
            Projection::SelfAttnQProj => ("q", 0, 4096),
            Projection::SelfAttnKProj => ("k", 1, 256),
            Projection::SelfAttnGateProj => ("gate", 2, 4096),
            _ => panic!("foreign PEFT site"),
        };
        assert_eq!(t.calls % 3, index);
        let chunk = t.calls / 3;
        t.calls += 1;
        let offset = CHUNKS[..chunk].iter().sum::<usize>();
        let rows = CHUNKS[chunk];
        for (v, w, ty) in [
            (x, 6656, DType::BF16),
            (base, width, DType::BF16),
            (&stock, width, DType::BF16),
            (residual, width, DType::F32),
        ] {
            assert_eq!(v.dims(), [1, rows, w]);
            assert_eq!(v.dtype(), ty);
        }
        let input = t.folder.join("x.bf16");
        let rounded = t.folder.join(format!("{key}.base.bf16"));
        for (path, live, stride, save) in [
            (&input, x, 2 * 6656, index == 0),
            (&rounded, base, 2 * width, true),
        ] {
            let current = bytes(live);
            if save && t.arm == "stock" {
                append(path, offset * stride, &current);
            } else {
                assert!(
                    read(path, offset * stride, rows * stride) == current,
                    "different live operand"
                );
            }
        }
        let (result, update) = if t.arm == "stock" {
            (stock, residual.clone())
        } else {
            let (a, b, scale) = factors;
            let factor = |v: &Tensor| {
                if t.arm.ends_with("view") {
                    v.t().unwrap().contiguous().unwrap().t().unwrap()
                } else {
                    v.clone()
                }
            };
            let (a, b) = (factor(a), factor(b));
            // 256 divides 1024. No actual chunk crosses an oracle tile.
            let first = (offset / TILE) * TILE;
            let count = TILE.min(TOKENS - first);
            assert!(offset + rows <= first + count);
            let operand = |live: &Tensor, path: &Path, w: usize| {
                if !t.arm.starts_with("scheduled") {
                    return live.clone();
                }
                let buf = read(path, first * 2 * w, count * 2 * w);
                let values = buf
                    .chunks_exact(2)
                    .map(|p| bf16::from_bits(u16::from_le_bytes([p[0], p[1]])))
                    .collect::<Vec<_>>();
                let tile = Tensor::from_vec(values, (1, count, w), live.device()).unwrap();
                // Use the current request's live operand at the consumed rows.
                tile.slice_set(&live.contiguous().unwrap(), 1, offset - first)
                    .unwrap();
                tile
            };
            let (y, r) = candle_layers::adapt::add_peft_lora_with_residual(
                &operand(x, &input, 6656),
                &operand(base, &rounded, width),
                &a,
                &b,
                scale,
            )
            .unwrap();
            let selected = |v: Tensor| {
                if t.arm.starts_with("scheduled") {
                    v.narrow(1, offset - first, rows)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                } else {
                    v
                }
            };
            (selected(y), selected(r))
        };
        append(
            &t.folder.join(format!("{}.{key}.f32le", t.arm)),
            offset * width * 4,
            &bytes(&update),
        );
        t.outputs[index].update(bytes(&result));
        result
    })
}
