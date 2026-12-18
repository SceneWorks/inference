//! SW-F405: MOSS PAG through the shared op's [`PagSpan`], bit-identical to the private splits it
//! replaced (kept verbatim below as oracles). MLX twins of the Candle
//! `shared_pag_span_is_bit_identical_to_the_retired_private_{t2i,edit}_split` proofs.
use super::*;

/// The private MOSS text-to-image PAG split this crate carried before SW-F405, verbatim.
#[allow(clippy::too_many_arguments)]
fn retired_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    rope: &Array,
    g: &Geometry,
    cancel: &CancelFlag,
    training: bool,
    edit: bool,
    perturbed_video_len: Option<i32>,
) -> Result<Array> {
    let shape = [q.shape()[0], q.shape()[1], g.heads, g.dim / g.heads];
    let q = rotate(&q.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let k = rotate(&k.reshape(&shape)?, rope)?
        .as_dtype(v.dtype())?
        .transpose_axes(&[0, 2, 1, 3])?;
    let v = v.reshape(&shape)?.transpose_axes(&[0, 2, 1, 3])?;
    let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
    let value_dtype = v.dtype();
    // CPU BF16 fast SDPA and explicit FP32 SDPA do not round identically. Use
    // the same differentiable computation for CPU deployment and training, then
    // restore the value dtype at their shared O-projection boundary. The Metal
    // inference fast path below is deliberately unchanged.
    let cpu_bf16 =
        value_dtype == Dtype::Bfloat16 && mlx_rs::Device::try_default()? == mlx_rs::Device::cpu();
    let sdpa = |query: &Array| -> Result<Array> {
        if edit {
            edit_attention(query, &k, &v, g, cancel)
        } else if training || cpu_bf16 {
            // Explicit differentiable SDPA: no evaluation of traced adapter activations.
            AttentionOp::attend_gemv_fp32_bhsd(query, &k, &v, scale)
        } else if v.dtype() == Dtype::Float32 {
            attention_fp32(query, &k, &v, scale, cancel)
        } else {
            AttentionOp::attend_bhsd(query, &k, &v, scale, AttnMask::None, active_attn_policy())
        }
    };
    let out = if let Some(video_len) = perturbed_video_len {
        let seq_len = shape[1];
        if video_len < 0 || video_len > seq_len {
            return Err(Error::Msg(
                "MOSS PAG video token length out of bounds".into(),
            ));
        }
        let v_video = slice_axis(&v, 2, 0, video_len)?;
        let text_len = seq_len - video_len;
        if text_len == 0 {
            v_video
        } else {
            let q_text = slice_axis(&q, 2, video_len, text_len)?;
            let attn_text = sdpa(&q_text)?;
            concatenate_axis(&[&v_video, &attn_text], 2)?
        }
    } else {
        sdpa(&q)?
    };
    Ok(out
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[shape[0], shape[1], g.dim])?)
}

/// The private MOSS edit-body PAG split this crate carried before SW-F405, verbatim.
#[allow(clippy::too_many_arguments)]
fn retired_edit_body_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    reference: &EditKeyValue,
    text: i32,
    perturb_video: bool,
    nag: Option<AttnNag<'_>>,
    g: &Geometry,
    cancel: &CancelFlag,
) -> Result<Array> {
    let video_len = v.shape()[2] - text;
    if text < 0 || video_len < 0 {
        return Err(Error::Msg(
            "MOSS edit body text/video length mismatch".into(),
        ));
    }
    let insert = |body: &Array, ref_part: &Array| -> Result<Array> {
        Ok(concatenate_axis(
            &[
                &slice_axis(body, 2, 0, text)?,
                ref_part,
                &slice_axis(body, 2, text, body.shape()[2] - text)?,
            ],
            2,
        )?)
    };
    let k_all = insert(k, &reference.0)?;
    let v_all = insert(v, &reference.1)?;
    if let Some(nag) = nag {
        let scale = 1.0 / (g.dim as f32 / g.heads as f32).sqrt();
        return Ok(nag_heads_attention(q, &k_all, &v_all, scale, nag)?.as_dtype(v.dtype())?);
    }
    if !perturb_video {
        return edit_attention(q, &k_all, &v_all, g, cancel);
    }
    let v_video = slice_axis(v, 2, text, video_len)?;
    if text == 0 {
        return Ok(v_video);
    }
    let q_text = slice_axis(q, 2, 0, text)?;
    let attn_text = edit_attention(&q_text, &k_all, &v_all, g, cancel)?;
    Ok(concatenate_axis(&[&attn_text, &v_video], 2)?)
}

fn same(a: &Array, b: &Array) -> bool {
    a.shape() == b.shape()
        && a.dtype() == b.dtype()
        && mlx_rs::ops::array_eq(a, b, false).unwrap().item::<bool>()
}

fn make(n: i32, offset: usize, shape: &[i32], dtype: Dtype) -> Array {
    let values: Vec<f32> = (0..n as usize)
        .map(|i| (((i * 11 + offset) % 37) as f32 - 18.0) / 16.0)
        .collect();
    Array::from_slice(&values, shape).as_dtype(dtype).unwrap()
}

type AttentionFn = fn(
    &Array,
    &Array,
    &Array,
    &Array,
    &Geometry,
    &CancelFlag,
    bool,
    bool,
    Option<i32>,
) -> Result<Array>;

const GEOMETRY: Geometry = Geometry {
    dim: 16,
    ffn: 24,
    heads: 2,
    layers: 2,
    text: 12,
    freq: 8,
    channels: 4,
};

/// Video-first rows `[video, text]`: the shared leading span is bit-identical to the retired
/// private split for every operand dtype policy, kernel route (ordinary, training, edit), span
/// length (none, empty, partial, whole) and a query-chunking budget.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn shared_pag_span_is_bit_identical_to_the_retired_private_t2i_split() {
    let g = GEOMETRY;
    let cancel = CancelFlag::new();
    let (video, text) = (2_i32, 3_i32);
    let seq = video + text;
    let r = rope(1, 2, text, g.dim / g.heads).unwrap();
    for (qk_dtype, v_dtype) in [
        (Dtype::Bfloat16, Dtype::Bfloat16),
        (Dtype::Float32, Dtype::Bfloat16),
        (Dtype::Float32, Dtype::Float32),
    ] {
        let q = make(seq * g.dim, 1, &[1, seq, g.dim], qk_dtype);
        let k = make(seq * g.dim, 5, &[1, seq, g.dim], qk_dtype);
        let v = make(seq * g.dim, 13, &[1, seq, g.dim], v_dtype);
        let r = r.as_dtype(v_dtype).unwrap();
        for (training, edit) in [(false, false), (true, false), (false, true)] {
            for budget in [None, Some((g.heads * seq * 2) as u64)] {
                for perturbed in [None, Some(0), Some(video), Some(seq)] {
                    let (retired, shared) = with_attention_budget(budget, || {
                        let run = |f: AttentionFn| {
                            f(&q, &k, &v, &r, &g, &cancel, training, edit, perturbed).unwrap()
                        };
                        (run(retired_attention), run(attention))
                    });
                    assert!(
                        same(&retired, &shared),
                        "{qk_dtype:?}/{v_dtype:?} training {training} edit {edit} {budget:?} \
                         {perturbed:?}"
                    );
                }
            }
        }
        assert!(attention(&q, &k, &v, &r, &g, &cancel, false, false, Some(seq + 1)).is_err());
        assert!(attention(&q, &k, &v, &r, &g, &cancel, false, false, Some(-1)).is_err());
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED transformer::pag_oracle_tests::shared_pag_span_is_bit_identical_to_the_retired_private_t2i_split"
    );
}

/// Edit body queries `[text, video]` over `[text, reference, video]` keys: the shared span (value
/// rows past the key-only reference rows) is bit-identical to the retired private split, perturbed
/// or not, for every text length including none and all, in BF16 and F32.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn shared_pag_span_is_bit_identical_to_the_retired_private_edit_split() {
    let g = GEOMETRY;
    let cancel = CancelFlag::new();
    let head = g.dim / g.heads;
    let (seq, references) = (7_i32, 5_i32);
    for dtype in [Dtype::Bfloat16, Dtype::Float32] {
        let body = |offset| {
            make(
                2 * g.heads * seq * head,
                offset,
                &[2, g.heads, seq, head],
                dtype,
            )
        };
        let (q, k, v) = (body(3), body(7), body(19));
        let reference_rows = |offset| {
            make(
                2 * g.heads * references * head,
                offset,
                &[2, g.heads, references, head],
                dtype,
            )
        };
        let reference = (reference_rows(23), reference_rows(29));
        for text in [0, 3, seq] {
            for perturb in [false, true] {
                let retired = retired_edit_body_attention(
                    &q, &k, &v, &reference, text, perturb, None, &g, &cancel,
                )
                .unwrap();
                let shared =
                    edit_body_attention(&q, &k, &v, &reference, text, perturb, None, &g, &cancel)
                        .unwrap();
                assert!(
                    same(&retired, &shared),
                    "{dtype:?} text {text} perturb {perturb}"
                );
            }
        }
        assert!(
            edit_body_attention(&q, &k, &v, &reference, seq + 1, true, None, &g, &cancel).is_err()
        );
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED transformer::pag_oracle_tests::shared_pag_span_is_bit_identical_to_the_retired_private_edit_split"
    );
}
