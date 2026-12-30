//! Shared host geometry for the two native Nano encoders.

use super::{ImageGeometry, TOKEN_EDGE};
use crate::nemochonk::{IMAGE_SIZE, VISION_HEADS, VISION_HIDDEN_SIZE};
use crate::{Error, Result};
use std::ops::Range;

pub const VISION_HEAD_DIM: usize = VISION_HIDDEN_SIZE / VISION_HEADS;

/// A checked image span, including the language marker after each row.
#[derive(Clone, Debug)]
pub struct ImageGrid {
    geometry: ImageGeometry,
    span: Range<usize>,
}

impl ImageGrid {
    pub fn new(geometry: ImageGeometry, span: Range<usize>) -> Result<Self> {
        let valid_edge = |n: usize| (1..=IMAGE_SIZE).contains(&n) && n.is_multiple_of(TOKEN_EDGE);
        let (rows, columns) = geometry.token_grid();
        if !valid_edge(geometry.width)
            || !valid_edge(geometry.height)
            || span.len() != rows * (columns + 1)
        {
            return Err(Error::InvalidRequest(
                "Nano image grid and span disagree".into(),
            ));
        }
        Ok(Self { geometry, span })
    }

    /// Full-width [patches, head_dim] tables for interleaved complex pairs.
    /// The first half uses even frequency indices with y, the second odd with x.
    pub fn rotary_tables(&self) -> (Vec<f32>, Vec<f32>) {
        let (h, w) = self.geometry.patch_grid();
        let pairs = VISION_HEAD_DIM / 2;
        let inverse: Vec<_> = (0..pairs)
            .map(|i| 10000.0_f32.powf(-((2 * i) as f32) / VISION_HEAD_DIM as f32))
            .collect();
        let mut cos = Vec::with_capacity(h * w * VISION_HEAD_DIM);
        let mut sin = Vec::with_capacity(h * w * VISION_HEAD_DIM);
        for y in 0..h {
            for x in 0..w {
                for (axis, first) in [(y, 0), (x, 1)] {
                    for freq in inverse.iter().skip(first).step_by(2) {
                        let (s, c) = (axis as f32 * freq).sin_cos();
                        cos.extend([c, c]);
                        sin.extend([s, s]);
                    }
                }
            }
        }
        (cos, sin)
    }

    /// Gather indices into [text chunk; projected rows]. Preserve row and end
    /// embeddings even when a chunk starts or stops exactly at a terminator.
    pub fn embedding_indices(&self, start: usize, count: usize) -> Result<Option<Vec<u32>>> {
        let (rows, columns) = self.geometry.token_grid();
        let end = start
            .checked_add(count)
            .ok_or_else(|| Error::InvalidRequest("Nano chunk offset overflow".into()))?;
        let first = start.max(self.span.start);
        let stop = end.min(self.span.end);
        if first >= stop {
            return Ok(None);
        }
        if count > i32::MAX as usize - rows * columns {
            return Err(Error::InvalidRequest(
                "Nano chunk exceeds native gather range".into(),
            ));
        }
        let mut gather: Vec<u32> = (0..count as u32).collect();
        for pos in first..stop {
            let local = pos - self.span.start;
            let row = local / (columns + 1);
            let column = local % (columns + 1);
            if column < columns {
                gather[pos - start] = (count + row * columns + column) as u32;
            }
        }
        Ok(Some(gather))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::vision::geometry;

    #[test]
    fn rectangular_grid_binds_frequency_parity_to_each_axis() {
        let grid = ImageGrid::new(geometry(29, 1).unwrap(), 4..7).unwrap();
        let (cos, sin) = grid.rotary_tables();
        assert_eq!(cos.len(), 8 * 128);
        assert_eq!(sin.len(), 8 * 128);
        // Row 1, column 2 in a four-column patch grid.
        let token = &sin[6 * 128..7 * 128];
        assert_eq!(token[0], 1f32.sin());
        assert_eq!(token[0], token[1]);
        assert!((token[2] - 0.7498942_f32.sin()).abs() < 1e-6);
        assert!((token[64] - (2.0 * 0.86596435_f32).sin()).abs() < 1e-6);
    }

    #[test]
    fn gather_skips_terminators_across_prefill_chunks() {
        let image = geometry(29, 29).unwrap();
        let grid = ImageGrid::new(image, 7..13).unwrap();
        assert_eq!(
            grid.embedding_indices(5, 9).unwrap().unwrap(),
            [0, 1, 9, 10, 4, 11, 12, 7, 8]
        );
        assert_eq!(grid.embedding_indices(8, 3).unwrap().unwrap(), [4, 1, 5]);
        assert_eq!(grid.embedding_indices(12, 2).unwrap().unwrap(), [0, 1]);
        assert_eq!(grid.embedding_indices(13, 7).unwrap(), None);
        assert!(grid.embedding_indices(usize::MAX, 2).is_err());
        assert!(ImageGrid::new(image, 7..12).is_err());
    }
}
