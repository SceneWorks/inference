//! Proof-only: follow a verified block's row choice through one layer. Every
//! product is replaced by unevaluated zeros while [`record`] runs.
use super::*;
use std::cell::RefCell;

thread_local! {
    static SEEN: RefCell<Option<Vec<bool>>> = const { RefCell::new(None) };
}

pub(super) fn note(by_row: bool) -> bool {
    SEEN.with_borrow_mut(|seen| seen.as_mut().map(|s| s.push(by_row)).is_some())
}

pub(super) fn zeros(p: &Projection, x: &Array) -> Result<Array> {
    let Projection::Dense { weight, .. } = p else {
        panic!("expected a dense stand-in")
    };
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = weight.shape()[0];
    Ok(Array::zeros::<half::bf16>(&shape)?)
}

fn record<T>(f: impl FnOnce() -> T) -> (T, Vec<bool>) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            SEEN.take();
        }
    }
    let _clear = Clear;
    SEEN.set(Some(Vec::new()));
    let out = f();
    (out, SEEN.take().unwrap())
}

/// Every product is a recorder and nothing is evaluated: this follows the
/// row choice from the layer entry to its eight projections and attention.
pub(crate) fn verify() -> Result<()> {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let (heads, head_dim, hidden, inter) = (2, 4, 8, 16);
        let mode = Some(glimmer::source::Mode::MlxQ8);
        let op = |out: i32, input: i32| -> Result<Projection> {
            Ok(Projection::Dense {
                weight: Array::zeros::<half::bf16>(&[out, input])?,
                bias: None,
            })
        };
        let unit = Array::ones::<f32>(&[hidden])?;
        let layer = LlamaLayer {
            input_ln: unit.clone(),
            post_ln: unit.clone(),
            pre_ff_ln: Some(unit.clone()),
            post_ff_ln: Some(unit.clone()),
            attn: Attention::Gqa(LlamaAttention {
                qkv: QkvWeights::Separate {
                    q: op(heads * head_dim, hidden)?,
                    kv: Some(KvProjection::separate(
                        op(head_dim, hidden)?,
                        op(head_dim, hidden)?,
                    )),
                },
                glimmer_gate: Some(Box::new(op(heads * head_dim, hidden)?)),
                glimmer_mode: mode,
                glimmer_training: false,
                o: op(hidden, heads * head_dim)?,
                q_norm: None,
                k_norm: None,
                v_norm: false,
                num_heads: heads,
                num_kv_heads: 1,
                head_dim,
                scale: 1.,
                eps: 1e-5,
                softcap: None,
                rope_interleaved: false,
                sliding_window: None,
                bidirectional_sliding: false,
                kind: LayerAttentionType::Full,
                stores_kv: false,
                upcast: false,
            }),
            ffn: Ffn::Dense(LlamaMlp {
                glimmer_mode: mode,
                gate_up: GateUp::Separate {
                    gate: op(inter, hidden)?,
                    up: op(inter, hidden)?,
                },
                down: op(hidden, inter)?,
                activation: DenseActivation::SiluFp32,
                upcast: false,
            }),
            eps: 1e-5,
            post_eps: 1e-5,
            layer_scalar: None,
            rope_slot: RopeSlot::Primary,
        };
        let x = Array::zeros::<half::bf16>(&[1, 2, hidden])?;
        // A global layer applies no RoPE, so the tables stay unread.
        let ropes = RopeTables::uniform(unit.clone(), unit);
        for (narrowing, by_row) in [
            (MaskNarrowing::Causal, false),
            (MaskNarrowing::CausalByRow, true),
        ] {
            let (out, seen) = record(|| {
                layer.forward(
                    &x,
                    &ropes,
                    AttnMask::Causal,
                    narrowing,
                    None,
                    0,
                    &mut SharedKv::default(),
                )
            });
            assert_eq!(out?.shape(), x.shape());
            assert_eq!(seen, [by_row; 9]);
        }
        Ok(())
    })
}
