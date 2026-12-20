# mlx-gen

Rust-native inference for generative **image and video** models on Apple [MLX](https://github.com/ml-explore/mlx), built on [`mlx-rs`](https://crates.io/crates/mlx-rs).

The MLX media engine is a Rust library consumed in-process. It implements the model stack descended from the Python `mflux` / `mlx-video` lineage and newer native providers through the backend-neutral `gen-core` contracts. Model families expose explicit registrations through their own crates. See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

**Supported models and capabilities**

The [macOS provider catalog](mlx-gen-catalog/src/lib.rs) owns the complete registered platform surface. Query its `ProviderRegistry` for the current generator, trainer, captioner, and transform descriptors, including the modes and precision tiers each exposes. The [catalog's manifest](mlx-gen-catalog/Cargo.toml) lists all composed provider packages, including utility APIs.

- **Image generation and editing:** models include FLUX, FLUX.2, FLUX.3, Qwen-Image and Qwen-Image-2.1, Stable Diffusion XL and 3.5, Kolors, Z-Image, SenseNova-U1, Ideogram, Krea 2 (including Raw), SANA (including Sprint), Anima, Iris, MOSS-Image, and Supra2.
- **Video and audio:** models include Wan, LTX, SCAIL-2, MiniMax H3, and Mochi. The catalog describes which modes and conditioning inputs each provider accepts.
- **Upscaling and restoration:** the catalog includes SeedVR2 image/video super-resolution and Kandinsky ImageSR; the shared PiD latent decoder is available in the providers that register its support.
- **Identity and utility:** PuLID-FLUX, InstantID, native face analysis, captioning, depth, CLIP, and SAM2/SAM3 segmentation and tracking.
- **Adapters and training:** provider registrations describe the available LoRA, LoKr, ControlNet, IP-Adapter, and native training capabilities. Training includes Anima and Krea 2 Raw alongside supported SDXL, Z-Image, Kolors, Wan and LTX providers.
- **Weights:** native snapshot loading and provider-specific conversion support; dense and packed affine Q4/Q8 tiers as declared by each provider. Offline conversion and parity tooling live in `tools/` and provider crates.

Requires a Mac with full Xcode + the Metal Toolchain (MLX's Metal kernels compile from source).

## Usage

mlx-gen is a Rust library workspace consumed in-process. Each model family lives in its own
provider crate and exports an explicit registry builder. Depend on `mlx-gen` plus the provider
families you want, then construct and query the exact catalog you intend to ship:

```toml
# Cargo.toml
[dependencies]
mlx-gen = { git = "https://github.com/SceneWorks/inference", tag = "runtime-2026.07.0" }
mlx-gen-z-image = { git = "https://github.com/SceneWorks/inference", tag = "runtime-2026.07.0" }
```

```rust
use mlx_gen::{GenerationOutput, GenerationRequest, LoadSpec, Progress, WeightsSource};

fn main() -> mlx_gen::gen_core::Result<()> {
    // Load a model by id from a Hugging Face snapshot directory.
    let spec = LoadSpec::new(WeightsSource::Dir("/path/to/Z-Image-Turbo".into()));
    let registry = mlx_gen_z_image::provider_registry()?;
    let model = registry.load("z_image_turbo", &spec)?;

    let req = GenerationRequest {
        prompt: "a red fox in a snowy forest".into(),
        width: 1024,
        height: 1024,
        seed: Some(42),
        ..Default::default()
    };

    let out = model.generate(&req, &mut |p| {
        if let Progress::Step { current, total } = p {
            println!("step {current}/{total}");
        }
    })?;

    if let GenerationOutput::Images(images) = out {
        let img = &images[0];
        // `img.pixels` is interleaved RGB (`img.width` × `img.height`); encode with any
        // image crate (e.g. `image::save_buffer`) to write a PNG.
        println!("generated {}×{}", img.width, img.height);
    }
    Ok(())
}
```

Inspect a family registry with `registry.generators()`, `registry.trainers()`, and
`registry.captioners()`, or use `mlx-gen-catalog` for the complete shipped MLX platform surface.
The SAM2 / SAM3 segmenters are plain utility APIs used directly, not through the registry.
(Prompt-refine —
Llama-3.2-3B-Instruct rewriting — is served through the `core-llm` LLM contract and lives in the
worker / candle-gen; mlx-gen's own `mlx-gen-prompt-refine` crate was retired by the mlx-llm
engine in sc-7158, and the `load_textllm` registry entry point was removed in sc-7189.)

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). You are free to
use, modify, and distribute mlx-gen, **including commercially**, under those terms.

## Acknowledgements

mlx-gen is an independent Rust reimplementation and includes no copied source,
but it stands on the work of others:

- [Apple MLX](https://github.com/ml-explore/mlx) (MIT) and [mlx-rs](https://crates.io/crates/mlx-rs) (Apache-2.0 OR MIT) — the on-device tensor stack
- [mflux](https://github.com/filipstrand/mflux) (MIT) — the MLX diffusion lineage mlx-gen diverged from and validates parity against
- [Apple mlx-examples](https://github.com/ml-explore/mlx-examples) (MIT)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0) — the upstream model architectures

See [NOTICE](NOTICE) for full attribution.
