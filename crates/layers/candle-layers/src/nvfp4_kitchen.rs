//! Kitchen NVFP4 checkpoint constructor.
pub use candle_quant_kernels::nvfp4_kitchen::Nvfp4KitchenExt;

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Result;
    use candle_quant_kernels::nvfp4::e4m3_to_f32;
    use candle_quant_kernels::nvfp4::{Nvfp4Tensor, NVFP4_BLOCK, SF_ATOM_COLS, SF_ATOM_ROWS};

    #[test]
    fn kitchen_parts_swap_only_the_nibble_order() -> Result<()> {
        let (rows, cols) = (128, 64);
        let mut packed = vec![0u8; rows * cols / 2];
        // Kitchen hi-first: even element code 1 in the high nibble, odd code 2 in the low nibble.
        packed[0] = 0x12;
        let mut scales = vec![0u8; Nvfp4Tensor::scale_tensor_len(rows, cols)];
        scales[Nvfp4Tensor::scale_offset_for(0, 0, cols / NVFP4_BLOCK)] = 0x38; // E4M3 1.0

        let tensor = Nvfp4Tensor::from_kitchen_parts(&packed, &scales, 2.0, rows, cols)?;
        assert_eq!(tensor.packed[0], 0x21);
        assert_eq!(
            tensor.scales, scales,
            "a single-atom weight's blocked scales are byte-exact: the atom-order permutation is \
             the identity when there is only one atom"
        );
        let dense = tensor.dequantize_to_vec();
        assert_eq!(dense[0], 1.0); // E2M1(1) 0.5 * scale 1.0 * global 2.0
        assert_eq!(dense[1], 2.0); // E2M1(2) 1.0 * scale 1.0 * global 2.0
        Ok(())
    }

    /// Multiple row and column atoms must preserve the external scale bytes exactly.
    #[test]
    fn kitchen_parts_preserve_block_scales_across_a_multi_atom_grid() -> Result<()> {
        // 256 rows = 2 row atoms; 128 cols = 8 blocks = 2 block atoms.
        let (rows, cols) = (256, 128);
        let blocks = cols / NVFP4_BLOCK;
        assert!(
            rows / SF_ATOM_ROWS > 1 && blocks / SF_ATOM_COLS > 1,
            "the fixture must have >1 atom in both dimensions or it proves nothing"
        );

        // Kitchen buffer: give each (row, block) a distinct, recoverable E4M3 code so a wrong slot
        // is a wrong *value*, not just a wrong address. Codes 0x30..0x40 are 0.5..1.875.
        let code_for = |r: usize, blk: usize| -> u8 { 0x30 + ((r / 32 + blk * 3) % 16) as u8 };
        let mut kitchen_scales = vec![0u8; Nvfp4Tensor::scale_tensor_len(rows, cols)];
        for r in 0..rows {
            for blk in 0..blocks {
                kitchen_scales[gen_core::blocked_scale_index(rows, blocks, r, blk)] =
                    code_for(r, blk);
            }
        }
        // Every element code 2 (E2M1 1.0), so the decoded value *is* the block scale × global.
        let packed = vec![0x22_u8; rows * cols / 2];
        let global = 4.0_f32;

        let tensor = Nvfp4Tensor::from_kitchen_parts(&packed, &kitchen_scales, global, rows, cols)?;

        assert_eq!(
            tensor.scales, kitchen_scales,
            "both use row-major scale atoms"
        );
        // Each scale landed in the container's own slot...
        for r in 0..rows {
            for blk in 0..blocks {
                assert_eq!(
                    tensor.scales[Nvfp4Tensor::scale_offset_for(r, blk, tensor.sf_cols)],
                    code_for(r, blk),
                    "scale for (row {r}, block {blk})"
                );
            }
        }
        // ...and the container's own dequant therefore recovers the value ComfyUI meant, element by
        // element. Column 100 sits in block 6, a different scale atom.
        let dense = tensor.dequantize_to_vec();
        for (r, c) in [(0_usize, 0_usize), (5, 100), (200, 100), (255, 127)] {
            let expected = e4m3_to_f32(code_for(r, c / NVFP4_BLOCK)) * global;
            assert_eq!(dense[r * cols + c], expected, "element ({r}, {c})");
        }
        Ok(())
    }

    /// Compare the exact native byte offsets to the independent external Kitchen producer,
    /// with multiple atoms in both directions.
    #[test]
    fn scale_offset_order_is_pinned_to_the_external_to_blocked_producer() {
        // A real-DiT-shaped multi-atom grid: 256 rows = 2 row atoms, 8 blocks = 2 block atoms. With a
        // single atom in either dimension the two atom walks coincide and this proves nothing.
        let (rows, blocks) = (256_usize, 8_usize);
        assert!(rows / SF_ATOM_ROWS > 1 && blocks / SF_ATOM_COLS > 1);
        for r in 0..rows {
            for blk in 0..blocks {
                assert_eq!(
                    Nvfp4Tensor::scale_offset_for(r, blk, blocks),
                    gen_core::blocked_scale_index(rows, blocks, r, blk),
                    "native offset for (row {r}, block {blk})"
                );
            }
        }

        // Two concrete bytes of the documented CUTLASS layout, so a reader can check the claim by
        // hand and so a mutation that happens to preserve the relations above still trips here.
        // Intra-atom: row 1 → slot 16 (`(1 % 32) * 16`); row 32 → slot 4 (`(32 / 32) * 4`). A
        // transpose of the intra formula swaps exactly these two.
        assert_eq!(Nvfp4Tensor::scale_offset_for(1, 0, 4), 16);
        assert_eq!(Nvfp4Tensor::scale_offset_for(32, 0, 4), 4);
        assert_eq!(Nvfp4Tensor::scale_offset_for(0, 4, 8), 512);
        assert_eq!(Nvfp4Tensor::scale_offset_for(128, 0, 8), 1024);
        assert_eq!(gen_core::blocked_scale_index(256, 8, 0, 4), 512);
    }

    /// The Kitchen constructor's per-tensor-scale gate shares [`non_finite_msg`] with the packer, so
    /// both name a NaN/inf the same way. Non-negativity stays a separate, separately-worded refusal.
    #[test]
    fn kitchen_parts_refuses_a_non_finite_or_negative_global_scale() {
        let (rows, cols) = (128_usize, 64_usize);
        let packed = vec![0u8; rows * cols / 2];
        let scales = vec![0u8; Nvfp4Tensor::scale_tensor_len(rows, cols)];

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let msg = Nvfp4Tensor::from_kitchen_parts(&packed, &scales, bad, rows, cols)
                .expect_err("non-finite global scale must be refused")
                .to_string();
            assert!(msg.contains("must be finite"), "got {msg}");
        }
        let msg = Nvfp4Tensor::from_kitchen_parts(&packed, &scales, -1.0, rows, cols)
            .expect_err("negative global scale must be refused")
            .to_string();
        assert!(msg.contains("must be non-negative"), "got {msg}");
    }
}
