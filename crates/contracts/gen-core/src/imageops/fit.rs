//! Caller-selected Crop/Pad. Models may subsequently resize these frames for their encoders,
//! but must not reinterpret the caller's framing. Pixel and coordinate transforms share this plan.
use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitMode {
    Crop,
    Pad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitGeometry {
    pub source_size: (u32, u32),
    pub canvas: (u32, u32),
    pub resized: (u32, u32),
    /// Kept xyxy rectangle in the virtual resized source.
    pub source_region: [u32; 4],
    /// Placement in the output canvas. Pad bars are opaque black.
    pub canvas_region: [u32; 4],
}

impl FitGeometry {
    pub fn new(source: (u32, u32), canvas: (u32, u32), mode: FitMode) -> Result<Self> {
        let (sw, sh) = source;
        let (w, h) = canvas;
        if [sw, sh, w, h].contains(&0) || [w, h].iter().any(|&v| v > i32::MAX as u32) {
            return Err(Error::Msg("fit: invalid image dimensions".into()));
        }
        let (resized, source_region, canvas_region) = match mode {
            FitMode::Crop => {
                let (rw, rh) = if u64::from(w) * u64::from(sh) >= u64::from(h) * u64::from(sw) {
                    (
                        u64::from(w),
                        (u64::from(sh) * u64::from(w)).div_ceil(u64::from(sw)),
                    )
                } else {
                    (
                        (u64::from(sw) * u64::from(h)).div_ceil(u64::from(sh)),
                        u64::from(h),
                    )
                };
                let rw = u32::try_from(rw)
                    .map_err(|_| Error::Msg("fit: resize width overflow".into()))?;
                let rh = u32::try_from(rh)
                    .map_err(|_| Error::Msg("fit: resize height overflow".into()))?;
                let (x, y) = ((rw - w) / 2, (rh - h) / 2);
                ((rw, rh), [x, y, x + w, y + h], [0, 0, w, h])
            }
            FitMode::Pad => {
                let (rw, rh, x, y) = super::contain_box(sw, sh, w, h);
                let (x, y) = (x as u32, y as u32);
                ((rw, rh), [0, 0, rw, rh], [x, y, x + rw, y + rh])
            }
        };
        Ok(Self {
            source_size: source,
            canvas,
            resized,
            source_region,
            canvas_region,
        })
    }

    /// Map continuous yxyx edges in the original oriented image to the fitted frame. Values
    /// outside the crop remain outside `[0,1]`; layout validation can reject a fully removed box.
    pub fn normalized_box(&self, mut v: [f64; 4]) -> [f64; 4] {
        let dx = f64::from(self.canvas_region[0]) - f64::from(self.source_region[0]);
        let dy = f64::from(self.canvas_region[1]) - f64::from(self.source_region[1]);
        for i in [0, 2] {
            v[i] = (v[i] * f64::from(self.resized.1) + dy) / f64::from(self.canvas.1);
        }
        for i in [1, 3] {
            v[i] = (v[i] * f64::from(self.resized.0) + dx) / f64::from(self.canvas.0);
        }
        v
    }

    /// RGB, RGBA (straight alpha), or a one-channel mask, using the exact same kept rectangle.
    /// RGBA is resampled in premultiplied space; Pad uses opaque black outside the source.
    pub fn apply(&self, pixels: &[u8], channels: usize) -> Result<Vec<u8>> {
        let (sw, sh) = (self.source_size.0 as usize, self.source_size.1 as usize);
        let expected = sw.checked_mul(sh).and_then(|n| n.checked_mul(channels));
        if ![1, 3, 4].contains(&channels) || expected != Some(pixels.len()) {
            return Err(Error::Msg(
                "fit: invalid pixel buffer or channel count".into(),
            ));
        }
        let (w, h) = (self.canvas.0 as usize, self.canvas.1 as usize);
        let len = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| Error::Msg("fit: output buffer overflow".into()))?;
        if self.source_size == self.canvas {
            return Ok(pixels.to_vec());
        }
        let mut premultiplied = Vec::new();
        let premultiply = channels == 4 && self.resized != self.source_size;
        let input = if premultiply {
            premultiplied.extend_from_slice(pixels);
            for p in premultiplied.chunks_exact_mut(4) {
                for c in 0..3 {
                    p[c] = ((u32::from(p[c]) * u32::from(p[3]) + 127) / 255) as u8;
                }
            }
            &premultiplied
        } else {
            pixels
        };
        let samples = super::resize_u8_window(
            input,
            (sw, sh),
            (self.resized.0 as usize, self.resized.1 as usize),
            self.source_region.map(|v| v as usize),
            channels,
            3.0,
            &super::lanczos3,
        )?;
        let mut out = vec![0; len];
        if channels == 4 {
            for p in out.chunks_exact_mut(4) {
                p[3] = 255;
            }
        }
        let rw = (self.source_region[2] - self.source_region[0]) as usize;
        let rh = (self.source_region[3] - self.source_region[1]) as usize;
        let (left, top) = (
            self.canvas_region[0] as usize,
            self.canvas_region[1] as usize,
        );
        for y in 0..rh {
            for x in 0..rw {
                let src = &samples[(y * rw + x) * channels..][..channels];
                let dst = &mut out[((y + top) * w + x + left) * channels..][..channels];
                for c in 0..channels {
                    dst[c] = src[c] as u8;
                }
                if premultiply && dst[3] > 0 {
                    for c in 0..3 {
                        dst[c] = (u32::from(dst[c]) * 255 / u32::from(dst[3])).min(255) as u8;
                    }
                }
            }
        }
        Ok(out)
    }
}
