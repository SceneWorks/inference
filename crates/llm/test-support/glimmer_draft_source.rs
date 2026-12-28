//! Original metadata and a sparse placeholder for the learned payload.
//! Only for Unix metadata probes. Never attach or load this as a model.
use core_llm::glimmer::draft::DraftTier;
use std::io::Write;
use std::path::Path;

pub fn write_metadata(folder: &Path, tier: DraftTier) {
    let (config, header) = match tier {
        DraftTier::Bf16 => (
            include_str!("../../contracts/core-llm/src/glimmer/draft/bf16.json"),
            include_str!("../testdata/glimmer/draft/bf16.header.json"),
        ),
        DraftTier::Int4 => {
            std::fs::write(
                folder.join("model.safetensors.index.json"),
                include_str!("../testdata/glimmer/draft/int4.index.json"),
            )
            .unwrap();
            std::fs::write(
                folder.join("packed_quant_config.json"),
                include_str!("../testdata/glimmer/draft/int4.quant.json"),
            )
            .unwrap();
            (
                include_str!("../../contracts/core-llm/src/glimmer/draft/int4.json"),
                include_str!("../testdata/glimmer/draft/int4.header.json"),
            )
        }
        DraftTier::Nvfp4 => {
            std::fs::write(
                folder.join("model.safetensors.index.json"),
                include_str!("../testdata/glimmer/draft/nvfp4.index.json"),
            )
            .unwrap();
            std::fs::write(
                folder.join("hf_quant_config.json"),
                include_str!("../testdata/glimmer/draft/nvfp4.quant.json"),
            )
            .unwrap();
            (
                include_str!("../../contracts/core-llm/src/glimmer/draft/nvfp4.json"),
                include_str!("../testdata/glimmer/draft/nvfp4.header.json"),
            )
        }
    };
    std::fs::write(folder.join("config.json"), config).unwrap();
    let weights = tier
        .artifact()
        .files
        .iter()
        .find(|f| f.path == "model.safetensors")
        .unwrap();
    let mut file = std::fs::File::create(folder.join(&weights.path)).unwrap();
    let mut bytes = header.trim_end_matches('\n').as_bytes().to_vec();
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&bytes).unwrap();
    file.set_len(weights.size).unwrap();
}
