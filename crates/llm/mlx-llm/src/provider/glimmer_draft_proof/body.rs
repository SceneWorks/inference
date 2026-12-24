//! Record outputs directly from the production operators. The selector
//! also evaluates the frozen axes, without feeding them into generation.
use super::*;
use crate::primitives::sampler::read_i32_array;
use std::collections::BTreeMap;

#[derive(Default)]
struct Capture {
    layer: usize,
    rows: BTreeMap<String, ([usize; 2], Vec<f32>)>,
}
thread_local! {static ACTIVE:RefCell<Option<Capture>>=const{RefCell::new(None)};}
pub(super) fn begin() {
    assert!(ACTIVE.replace(Some(Capture::default())).is_none());
}
fn active(f: impl FnOnce(&mut Capture)) {
    ACTIVE.with_borrow_mut(|capture| {
        if let Some(c) = capture {
            f(c)
        }
    });
}
impl Capture {
    fn save(&mut self, name: String, data: &Array, rows: usize) {
        let values = to_f32_host(data).unwrap();
        let shape = [rows, values.len() / rows];
        assert!(self.rows.insert(name, (shape, values)).is_none());
    }
    fn sampled(&mut self, name: String, data: &Array) {
        let n = data.shape()[1];
        let indices = Array::from_slice(&[0, (n - 1) / 2, n - 1], &[3]);
        self.save(name, &data.take_axis(&indices, 1).unwrap(), 3);
    }
    fn finish(self, proof: &NativeProof, prefix: &str) {
        for (key, (shape, values)) in self.rows {
            proof
                .write_f32(&format!("{prefix}.{key}.f32le"), shape, &values)
                .unwrap();
        }
    }
}
pub(crate) fn peft_observe(target: &str, plane: &str, data: &Array) {
    super::image::peft(target, plane, data);
    active(|c| {
        let name = format!("{target}.{plane}");
        if !c.rows.contains_key(&name) {
            assert_eq!(
                data.dtype(),
                if plane == "residual" {
                    Dtype::Float32
                } else {
                    Dtype::Bfloat16
                }
            );
            let flat = data.reshape(&[-1, *data.shape().last().unwrap()]).unwrap();
            c.save(name, &flat.take_axis(Array::from_int(0), 0).unwrap(), 1);
        }
    });
}
pub(super) fn finish_adapter(proof: &NativeProof) {
    let captured = ACTIVE.take().unwrap();
    assert_eq!(captured.rows.len(), 8 * 4);
    captured.finish(proof, "witness");
}
pub(crate) fn context(fc: &Array, norm: &Array) {
    active(|c| {
        c.sampled("context_fc".into(), fc);
        c.sampled("context_norm".into(), norm);
    });
}
pub(crate) fn context_layer(i: usize, k: &Array, rotated: &Array, v: &Array) {
    active(|c| {
        for (name, x) in [("k_norm", k), ("k_rope", rotated), ("v", v)] {
            c.sampled(format!("layer{i}_context_{name}"), x);
        }
    });
}
pub(crate) fn attention(i: usize, x: &Array) {
    active(|c| c.layer = i);
    layer_row("attn_pre", x);
}
pub(crate) fn qk(stage: &str, q: &Array, k: &Array) {
    active(|c| {
        for (name, x) in [("q", q), ("k", k)] {
            c.save(
                format!("layer{}_{name}_{stage}", c.layer),
                x,
                x.shape()[1] as usize,
            );
        }
    });
}
pub(crate) fn layer_row(name: &str, data: &Array) {
    active(|c| {
        c.save(
            format!("layer{}_{name}", c.layer),
            data,
            data.shape()[1] as usize,
        )
    });
}
pub(crate) fn selector(hidden: &Array) {
    active(|c| c.save("selector_hidden".into(), hidden, hidden.shape()[0] as usize));
}

/// The frozen draft cases: name, context end, block rows and anchor.
pub(super) const CASES: [(&str, usize, usize, i32); 3] = [
    ("short", 11, 16, 2391),
    ("budget", 37, 5, 51),
    ("window", 2060, 16, 200008),
];

pub(super) fn start(end: usize) -> usize {
    end.saturating_sub(g::SLIDING_WINDOW - 1)
}

/// The frozen target rows before `end`.
pub(super) fn taps(block: &BlockDraft, end: usize) -> Array {
    let layers = [1, 13, 25, 37, 49];
    let start = start(end);
    let mut taps = Vec::with_capacity((end - start) * layers.len() * g::HIDDEN_SIZE);
    for p in start..end {
        for layer in layers {
            for f in 0..g::HIDDEN_SIZE {
                taps.push(
                    (((17 * p + 31 * layer + 13 * f + p * f % 97) % 257) as f32 - 128.) / 128.,
                );
            }
        }
    }
    Array::from_slice(
        &taps,
        &[1, (end - start) as i32, block.config().tap_width() as i32],
    )
    .as_dtype(Dtype::Bfloat16)
    .unwrap()
}

pub(super) fn draft(proof: &NativeProof, model: &CausalLm, block: &BlockDraft) {
    let BlockDraft::DFlash2(draft) = block else {
        panic!("expected DFlash2")
    };
    let layers = [1, 13, 25, 37, 49];
    assert_eq!(block.config().target_layer_ids, layers);
    for (name, end, len, anchor) in CASES {
        let start = start(end);
        let x = taps(block, end);
        let mut ctx = block.new_context(start as i32);
        begin();
        block.append_context(&mut ctx, &x).unwrap();
        drop(x);
        assert_eq!(ctx.next_position(), end as i32);
        assert_eq!(ctx.rows(), (end - start) as i32);
        let mut tokens = vec![201818; len];
        tokens[0] = anchor;
        let embeds = model.embed_raw(&input_ids(&tokens)).unwrap();
        let rows = draft.block(&ctx, &embeds).unwrap();
        let logits = model
            .lm_head_raw(&rows)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let (cand, actual) = draft
            .table(&rows, anchor, &|x| model.lm_head_raw(x))
            .unwrap();
        let n = len - 1;
        let mut capture = ACTIVE.take().unwrap();
        capture.save("raw_embeddings".into(), &embeds, len);
        capture.save("block_hidden".into(), &rows, n);
        capture.save("raw_logits".into(), &logits, n);
        capture.save("actual_selector_scores".into(), &actual, n);
        let ids = read_i32_array(&cand).unwrap();
        let candidate_file = format!("{name}.candidate_ids.i32le");
        proof.write_i32(&candidate_file, [n, 16], &ids).unwrap();
        let receivers = ids
            .chunks_exact(16)
            .map(<[i32]>::to_vec)
            .collect::<Vec<_>>();
        let senders = std::iter::once(vec![anchor; 16])
            .chain(receivers[..n - 1].iter().cloned())
            .collect::<Vec<_>>();
        proof
            .write_axes(
                &format!("{name}.actual_selector_axes.json"),
                &senders,
                &receivers,
            )
            .unwrap();
        let frozen = std::fs::read(
            proof
                .draft_reference_path
                .as_ref()
                .unwrap()
                .join(candidate_file),
        )
        .unwrap();
        assert_eq!(frozen.len(), n * 16 * 4);
        let canonical = frozen
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert!(canonical
            .iter()
            .all(|id| (0..g::VOCAB_SIZE as i32).contains(id)));
        let frozen_ids = Array::from_slice(&canonical, &[n as i32, 16]);
        let scores = draft
            .score_candidates(&rows, anchor, &logits, &frozen_ids)
            .unwrap();
        capture.save("selector_scores".into(), &scores, n);
        capture.finish(proof, name);
    }
}
