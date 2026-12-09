//! Offline packing entry point. Requires the exact gated BF16 source snapshot.
use std::path::Path;

use gen_core_family::ideogram_4_6::artifacts::AffineTier;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [source, destination, tier] = args.as_slice() else {
        return Err(
            "usage: ideogram_46_pack <pinned-bf16-snapshot> <new-pack-root> <q4|q8>".into(),
        );
    };
    let tier = match tier.to_str() {
        Some("q4") => AffineTier::Q4,
        Some("q8") => AffineTier::Q8,
        _ => return Err("Ideogram 4.6 affine tier must be q4 or q8".into()),
    };
    mlx_gen_ideogram::convert::pack_dev_snapshot(Path::new(source), Path::new(destination), tier)?;
    Ok(())
}
