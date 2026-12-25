use super::*;
use half::{bf16, f16};
use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp};

#[cfg(feature = "model-inference-proof")]
mod probe;

/// Lane 0 of the kernel's xor-shuffle tree.
fn lanes_sum(mut lanes: [f32; 32]) -> f32 {
    for offset in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            *sum += before[lane ^ offset];
        }
    }
    lanes[0]
}

/// The kernel's FP32 sums for one row `x`, element for element.
fn sums(k: usize, n: usize, add: impl Fn(f32, usize, std::ops::Range<usize>) -> f32) -> Vec<f32> {
    (0..n)
        .map(|output| {
            let mut lanes = [0f32; 32];
            for start in (0..k).step_by(8) {
                let lane = &mut lanes[start / 8 % 32];
                *lane = add(*lane, output * k, start..k.min(start + 8));
            }
            lanes_sum(lanes)
        })
        .collect()
}

fn dense_sums(w: &[f32], x: &[f32]) -> Vec<f32> {
    sums(x.len(), w.len() / x.len(), |lane, row, range| {
        range.fold(lane, |sum, i| w[row + i].mul_add(x[i], sum))
    })
}

/// The kernel's arithmetic for one row `x`, in the bits of each output.
fn reference(matrix: Matrix<'_>, x: &[bf16]) -> Vec<u16> {
    let host = |a: &Array| -> Vec<f32> {
        let values = a.as_slice::<bf16>();
        values.iter().map(|v| v.to_f32()).collect()
    };
    let x: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let k = x.len();
    let sums = match matrix {
        Matrix::Dense(w) => dense_sums(&host(w), &x),
        Matrix::Fractional([codes, scales, offsets]) => {
            let codes = codes.as_slice::<u8>();
            let [scales, offsets] = [scales, offsets].map(|a| a.as_slice::<f16>());
            let weights: Vec<f32> = (0..2 * codes.len())
                .map(|i| {
                    let code = codes[i / 2] >> (4 * (i % 2)) & 15;
                    let [scale, offset] = [scales, offsets].map(|a| a[i / 256].to_f32());
                    bf16::from_f32((f32::from(code) + offset) * scale).to_f32()
                })
                .collect();
            dense_sums(&weights, &x)
        }
        Matrix::Affine(q) => {
            let (words, scales, biases) =
                (q.weight.as_slice::<u32>(), host(&q.scales), host(&q.biases));
            sums(k, scales.len() * 32 / k, |lane, row, range| {
                let group = (row + range.start) / 32;
                let (mut part, mut x_sum) = (0f32, 0f32);
                for i in range {
                    let code = words[(row + i) / 4].to_le_bytes()[(row + i) % 4];
                    part = f32::from(code).mul_add(x[i], part);
                    x_sum += x[i];
                }
                biases[group].mul_add(x_sum, scales[group].mul_add(part, lane))
            })
        }
    };
    let round = |v: f32| bf16::from_f32(v).to_bits();
    sums.into_iter().map(round).collect()
}

fn bits(a: &Array) -> Result<Vec<u16>> {
    a.eval()?;
    Ok(a.as_slice::<bf16>().iter().map(|v| v.to_bits()).collect())
}

/// Seeded normal BF16 values, by tiles so that a large matrix needs no FP32 copy of itself.
fn noise(seed: &mut u64, shape: [i32; 2], scale: f32) -> Result<Array> {
    const TILE: i32 = 8192;
    let tiles = (0..shape[0])
        .step_by(TILE as usize)
        .map(|start| {
            *seed += 1;
            let tile = mlx_rs::random::normal::<f32>(
                &[TILE.min(shape[0] - start), shape[1]],
                None,
                None,
                Some(&mlx_rs::random::key(*seed)?),
            )?
            .multiply(Array::from_f32(scale))?
            .as_dtype(Dtype::Bfloat16)?;
            tile.eval()?;
            Ok(tile)
        })
        .collect::<Result<Vec<_>>>()?;
    let out = concatenate_axis(&tiles.iter().collect::<Vec<_>>(), 0)?;
    out.eval()?;
    Ok(out)
}

/// `half` `[rows, width / 2]`, and after it the same values moved on by `shift` places, negated if
/// `negate`. The products of such a weight and such a row cancel between lanes. What is left is
/// their FP32 rounding, so another order of the sum shows in the bits; with plain noise the last
/// rounding to BF16 hides it.
fn cancelling(half: &Array, shift: i32, negate: bool) -> Result<Array> {
    let end = half.shape()[1] - shift;
    let (head, tail) = (half.try_index((.., ..end))?, half.try_index((.., end..))?);
    let moved = concatenate_axis(&[tail, head], 1)?;
    let moved = if negate { moved.negative()? } else { moved };
    let out = concatenate_axis(&[half, &moved], 1)?;
    out.eval()?;
    Ok(out)
}

/// Activation rows for the weights below.
fn row_noise(seed: &mut u64, rows: i32, k: i32) -> Result<Array> {
    cancelling(&noise(seed, [rows, k / 2], 1.)?, GROUP_SIZE, false)
}

fn dense_noise(seed: &mut u64, n: i32, k: i32) -> Result<Array> {
    cancelling(&noise(seed, [n, k / 2], 0.02)?, GROUP_SIZE, true)
}

/// Every code, and scales and offsets that reach the ends of FP16: subnormal, largest and either sign,
/// beside ordinary ones. An odd number of groups moves them over the rows.
fn fractional_noise(n: i32, k: i32) -> Result<[Array; 3]> {
    let words: Vec<u32> = (0..(n * k / 8) as u32)
        .map(|i| (i ^ (i >> 15)).wrapping_mul(0x9e37_79b1) ^ (i >> 7))
        .collect();
    let codes = Array::from_slice(&words, &[n, k / 8]).view::<u8>()?;
    codes.eval()?;
    let table = |values: &[f32], step: usize| {
        let of = |i: usize| f16::from_f32(values[i * step % values.len()]);
        let values: Vec<f16> = (0..(n * k / 256) as usize).map(of).collect();
        Array::from_slice(&values, &[n, k / 256])
    };
    let tiny = f16::from_bits(1).to_f32();
    Ok([
        codes,
        table(&[0.013, -0.7, tiny, 1.1, -3.3 * tiny, 0.0021, 0.37], 1),
        table(
            &[-7.5, -6.1, 65504., -15., 0., -8.25, -0.0, 3. * tiny, -9.4],
            2,
        ),
    ])
}

fn affine_noise(seed: &mut u64, n: i32, k: i32) -> Result<QuantizedLinear> {
    let words = mlx_rs::ops::arange::<_, u32>(None, n * (k / 8), None)?
        .multiply(Array::from_slice(&[0x9e37_79b1u32], &[1]))?
        .reshape(&[n, k / 8])?;
    let table =
        |seed: &mut u64, scale| cancelling(&noise(seed, [n, k / GROUP_SIZE / 2], scale)?, 1, true);
    Ok(QuantizedLinear {
        weight: cancelling(&words, GROUP_SIZE / 4, false)?,
        scales: table(seed, 0.001)?,
        biases: table(seed, 0.1)?,
        group_size: GROUP_SIZE,
        bits: 8,
        bias: None,
    })
}

/// Raw products only. Every row count, layout and tile gives each row the arithmetic written out in
/// [`reference`], also for counts no tile divides.
#[test]
fn block_products_have_the_bits_of_the_row_contract() -> Result<()> {
    if crate::test_device::without_metal() {
        return Ok(());
    }
    let (n, k, most, mut seed) = (37, 768, 35, 0);
    let weight = dense_noise(&mut seed, n, k)?;
    let packed = affine_noise(&mut seed, n, k)?;
    let fractional = fractional_noise(n, k)?;
    let x = row_noise(&mut seed, most, k)?;
    let bf = Dtype::Bfloat16;
    for matrix in [
        Matrix::Dense(&weight),
        Matrix::Affine(&packed),
        Matrix::Fractional(fractional.each_ref()),
    ] {
        let expected: Vec<u16> = x
            .as_slice::<bf16>()
            .chunks_exact(k as usize)
            .flat_map(|row| reference(matrix, row))
            .collect();
        assert!(expected.iter().any(|v| v & 0x7fff != 0));
        for rows in [1, 3, 8, most] {
            let x = x.try_index((..rows, ..))?;
            let expected = &expected[..(rows * n) as usize];
            for shape in [[1, rows, k], [rows, 1, k]] {
                let x = x.reshape(&shape)?;
                for (rows, outputs) in [(8, 4), (8, 8), (4, 16), (16, 4), (32, 2)] {
                    let tile = Tile { rows, outputs };
                    let y = product(matrix, &x, tile, bf)?;
                    assert_eq!(y.shape(), [shape[0], shape[1], n]);
                    assert_eq!(bits(&y)?, expected, "{shape:?} {tile:?}");
                }
                let sums = product(matrix, &x, TILE, Dtype::Float32)?.as_dtype(bf)?;
                assert_eq!(bits(&sums)?, expected, "{shape:?} sums");
            }
        }
        let y = match matrix {
            Matrix::Dense(w) => dense(w, &x)?,
            Matrix::Affine(q) => affine(q, &x)?,
            Matrix::Fractional(operands) => fractional_as(operands, &x, bf)?,
        };
        assert_eq!(bits(&y)?, expected);
    }
    Ok(())
}

/// The FP32 products of a LoRA, for ranks that fill no lane, one lane in part, or several.
#[test]
fn fp32_products_have_the_bits_of_the_row_contract_at_any_width() -> Result<()> {
    if crate::test_device::without_metal() {
        return Ok(());
    }
    let host = |a: &Array| -> Result<Vec<f32>> {
        a.eval()?;
        Ok(a.as_slice::<f32>().to_vec())
    };
    let normal = |seed: u64, shape: &[i32]| -> Result<Array> {
        let key = mlx_rs::random::key(seed)?;
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?;
        x.eval()?;
        Ok(x)
    };
    let word = |v: &f32| v.to_bits();
    for k in [1, 6, 8, 20, 300] {
        let n = 37;
        let (w, x) = (normal(1, &[n, k])?, normal(2, &[5, k])?);
        let (weights, rows) = (host(&w)?, host(&x)?);
        let expected: Vec<u32> = rows
            .chunks_exact(k as usize)
            .flat_map(|row| dense_sums(&weights, row))
            .map(|v| v.to_bits())
            .collect();
        for rows in [1, 5] {
            let y = dense(&w, &x.try_index((..rows, ..))?)?;
            let bits: Vec<u32> = host(&y)?.iter().map(word).collect();
            assert_eq!(bits, expected[..(rows * n) as usize], "k={k} rows={rows}");
        }
    }
    Ok(())
}

/// Rows past one dispatch keep their bits and their order.
#[test]
fn block_products_split_long_inputs_without_a_change() -> Result<()> {
    if crate::test_device::without_metal() {
        return Ok(());
    }
    let (n, k, rows, mut seed) = (5, 64, 2 * DISPATCH_ROWS + 3, 0);
    let w = dense_noise(&mut seed, n, k)?;
    let x = row_noise(&mut seed, rows, k)?;
    let expected: Vec<u16> = x
        .as_slice::<bf16>()
        .chunks_exact(k as usize)
        .flat_map(|row| reference(Matrix::Dense(&w), row))
        .collect();
    let y = dense(&w, &x.reshape(&[1, rows, k])?)?;
    assert_eq!(y.shape(), [1, rows, n]);
    assert_eq!(bits(&y)?, expected);
    Ok(())
}

/// The Rust binding has no math-mode argument, so this pins the mode itself. Fast math may cancel
/// `(x + y) - x` to `y`; safe math keeps the rounding of the sum. The control shows that this
/// compiler does cancel it when it may.
#[test]
fn block_kernels_compile_in_safe_math_mode() -> Result<()> {
    if crate::test_device::without_metal() {
        return Ok(());
    }
    let run = |name: &str, header: &str| -> Result<Vec<f32>> {
        let kernel = MetalKernel::with_options(
            name,
            &["x", "y"],
            &["out"],
            "const uint i = thread_position_in_grid.x; out[i] = (x[i] + y[i]) - x[i];",
            header,
            true,
            false,
        )?;
        let x = Array::from_slice(&[1e8f32; 32], &[32]);
        let y = Array::from_slice(&[1f32; 32], &[32]);
        let out = kernel
            .apply()
            .inputs([&x, &y])
            .output_shape(vec![32], Dtype::Float32)
            .launch(name, &[&x, &y], [32, 1, 1], [32, 1, 1])?
            .run_device(Stream::task_local_or_default())?
            .pop()
            .expect("one output");
        out.eval()?;
        Ok(out.as_slice::<f32>().to_vec())
    };
    let fast = HEADER.replace("math_mode(safe)", "math_mode(fast)");
    assert_ne!(fast, HEADER);
    assert_eq!(run("sceneworks_math_mode_safe", HEADER)?, [0f32; 32]);
    assert_eq!(run("sceneworks_math_mode_fast", &fast)?, [1f32; 32]);
    Ok(())
}

/// Shapes and formats the kernel has no arithmetic for are refused before a launch.
#[test]
fn block_products_refuse_other_operands() -> Result<()> {
    if crate::test_device::without_metal() {
        return Ok(());
    }
    let bf = |shape: &[i32]| Array::zeros::<bf16>(shape);
    let weight = bf(&[4, 64])?;
    for x in [
        bf(&[1, 1, 32])?,
        bf(&[0, 64])?,
        Array::zeros::<f32>(&[1, 1, 64])?,
    ] {
        assert!(dense(&weight, &x).is_err(), "{:?}", x.shape());
    }
    assert!(dense(&bf(&[1, 4])?, &bf(&[2, 4])?).is_err());
    let mut packed = affine_noise(&mut 0, 4, 64)?;
    let x = bf(&[1, 1, 64])?;
    affine(&packed, &x)?;
    packed.bias = Some(bf(&[4])?);
    assert!(affine(&packed, &x).is_err());
    // Six scales, which MLX would bind in an address space the kernel does not take.
    assert!(affine(&affine_noise(&mut 0, 3, 64)?, &x).is_err());
    packed.bias = None;
    packed.group_size = 64;
    assert!(affine(&packed, &x).is_err());
    Ok(())
}
