// Shared source-defined image cases and captured upstream outputs, used by both backend tests.
#[derive(Clone, Copy)]
pub struct Case {
    pub reference_name: &'static str,
    pub width: u32,
    pub height: u32,
    pub crf: u8,
    pub input: &'static [u8],
    pub golden: &'static [u8],
}
impl Case {
    pub fn output_size(&self) -> (u32, u32) {
        (self.width / 2 * 2, self.height / 2 * 2)
    }

    pub fn version(&self) -> &'static str {
        match self.crf {
            18 => "2.5.0",
            33 => "2.3.0",
            _ => panic!("unknown fixture CRF"),
        }
    }

    pub fn expected_ncfhw(&self) -> Vec<f32> {
        (0..3)
            .flat_map(|channel| {
                self.golden
                    .chunks_exact(3)
                    .map(move |pixel| 2.0 * (pixel[channel] as f32 / 255.0) - 1.0)
            })
            .collect()
    }
}

pub const CASES: [Case; 4] = [
    Case {
        reference_name: "odd_chroma_crf18.rgb",
        width: 65,
        height: 49,
        crf: 18,
        input: include_bytes!("odd_chroma.rgb"),
        golden: include_bytes!("odd_chroma_crf18.rgb"),
    },
    Case {
        reference_name: "odd_chroma_crf33.rgb",
        width: 65,
        height: 49,
        crf: 33,
        input: include_bytes!("odd_chroma.rgb"),
        golden: include_bytes!("odd_chroma_crf33.rgb"),
    },
    Case {
        reference_name: "even_detail_crf18.rgb",
        width: 72,
        height: 56,
        crf: 18,
        input: include_bytes!("even_detail.rgb"),
        golden: include_bytes!("even_detail_crf18.rgb"),
    },
    Case {
        reference_name: "even_detail_crf33.rgb",
        width: 72,
        height: 56,
        crf: 33,
        input: include_bytes!("even_detail.rgb"),
        golden: include_bytes!("even_detail_crf33.rgb"),
    },
];

pub fn test_program() -> std::path::PathBuf {
    std::env::var_os("LTX_CODEC_TEST_FFMPEG").map_or_else(|| "ffmpeg".into(), Into::into)
}

/// App's current pinned FFmpeg 7.1 is byte-identical; system FFmpeg 9.0.1 has a small
/// RGB conversion difference on the odd fixture (max three channel values, mean <=1.164).
pub fn tolerances() -> (f32, f32) {
    if std::env::var_os("LTX_CODEC_TEST_EXACT").is_some() {
        (0.0, 0.0)
    } else {
        (3.0, 1.2)
    }
}
