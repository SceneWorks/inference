//! SW-7522: the SDXL routes price an active NAG request at the long-prompt chunker's request-wide
//! window count (`77 x windows` caption rows on both sides), through the `Generator` trait on
//! weight-free generators whose only real inputs are CLIP-shaped tokenizer files.

use std::path::Path;

use candle_gen::gen_core::{
    self, FeatureParams, GenerationRequest, Generator, LoadSpec, NagConfig, NagRequestShape,
    WeightsSource,
};

use crate::long_prompt::tokenizer_tests::write_clip_shaped_tokenizer;
use crate::SDXL_NAG_WORKSPACE;

/// `n` words of the test tokenizer's vocabulary: `n` content ids, `n + 2` with BOS/EOS.
fn words(n: usize) -> String {
    (0..n)
        .map(|i| format!("w{}", i % 64))
        .collect::<Vec<_>>()
        .join(" ")
}

fn active(negative: &str) -> NagConfig {
    NagConfig {
        negative_prompt: negative.into(),
        ..Default::default()
    }
}

fn request(prompt: &str, nag: Option<NagConfig>) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        width: 1024,
        height: 1024,
        count: 1,
        guidance: Some(1.0),
        features: FeatureParams {
            nag,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The SDXL NAG law at `rows` caption rows on both sides, txt2img at 1024².
fn law(rows: u64) -> u64 {
    SDXL_NAG_WORKSPACE.incremental_workspace_bytes(1024, 1024, 1, rows, rows, 0)
}

/// A weight-free spec whose two CLIP tokenizer components are `tokenizer` (never read when `None`).
fn spec(dir: &Path, tokenizer: Option<&Path>) -> LoadSpec {
    let tokenizer = tokenizer.map_or_else(|| dir.join("missing.json"), Path::to_path_buf);
    LoadSpec::new(WeightsSource::Dir(dir.join("snapshot")))
        .with_component("tokenizer_clip_l", WeightsSource::File(tokenizer.clone()))
        .with_component("tokenizer_clip_bigg", WeightsSource::File(tokenizer))
        .with_component(
            "vae_fp16_fix",
            WeightsSource::File(dir.join("vae.safetensors")),
        )
}

fn price(generator: &dyn Generator, req: &GenerationRequest) -> Option<u64> {
    generator.request_nag_workspace_bytes(req).unwrap()
}

/// The pricing contract every tokenizer-holding SDXL generator keeps.
fn assert_prices_the_window_count(generator: &dyn Generator) {
    // A 300-token prompt chunks into ceil(300 / 75) = 4 windows: 308 rows on both captions.
    let long = request(&words(300), Some(active("w1 w2")));
    assert_eq!(price(generator, &long), Some(law(308)));
    // The shared default prices one window per caption and falls short.
    let default = gen_core::nag_request_workspace_bytes(
        &generator.descriptor().capabilities,
        &long,
        NagRequestShape::of(&long),
    )
    .unwrap();
    assert_eq!(default, Some(law(77)));
    assert!(price(generator, &long) > default);

    // A short prompt prices exactly the old 77-row default, through the chunk boundary: 75 content
    // ids (77 with BOS/EOS) still fit one window, 76 need two.
    let short = request("w1 w2 w3", Some(active("w4")));
    assert_eq!(
        price(generator, &short),
        gen_core::nag_request_workspace_bytes(
            &generator.descriptor().capabilities,
            &short,
            NagRequestShape::of(&short),
        )
        .unwrap()
    );
    assert_eq!(price(generator, &short), Some(law(77)));
    let fits = request(&words(75), Some(active("w4")));
    assert_eq!(price(generator, &fits), Some(law(77)));
    let spills = request(&words(76), Some(active("w4")));
    assert_eq!(price(generator, &spills), Some(law(154)));

    // A negative longer than the prompt drives the common count.
    let negative = request("w1", Some(active(&words(300))));
    assert_eq!(price(generator, &negative), Some(law(308)));

    // `count` multiplies the price.
    let mut batch = long.clone();
    batch.count = 2;
    assert_eq!(price(generator, &batch), Some(2 * law(308)));
}

fn inactive() -> [Option<NagConfig>; 3] {
    [
        None,
        Some(NagConfig {
            phi: 0.0,
            ..active("w1")
        }),
        Some(NagConfig {
            alpha: 0.0,
            ..active("w1")
        }),
    ]
}

#[test]
fn sdxl_prices_nag_at_the_long_prompt_window_count() {
    let tmp = tempfile::tempdir().unwrap();
    let tokenizer = write_clip_shaped_tokenizer(tmp.path());
    let registry = crate::provider_registry().unwrap();
    let generator = registry
        .load(crate::MODEL_ID, &spec(tmp.path(), Some(&tokenizer)))
        .expect("weight-free sdxl load");
    assert_prices_the_window_count(generator.as_ref());

    // Inactive NAG prices nothing before any other work: these tokenizer files do not exist.
    let unread = registry
        .load(crate::MODEL_ID, &spec(tmp.path(), None))
        .expect("weight-free sdxl load");
    for nag in inactive() {
        assert_eq!(price(unread.as_ref(), &request(&words(300), nag)), None);
    }
    // Active NAG reads the tokenizers; a missing one is an error, never a silent default.
    assert!(unread
        .request_nag_workspace_bytes(&request("w1", Some(active("w2"))))
        .is_err());
}

#[test]
fn sdxl_control_prices_nag_at_the_long_prompt_window_count() {
    let tmp = tempfile::tempdir().unwrap();
    let tokenizer = write_clip_shaped_tokenizer(tmp.path());
    let registry = crate::provider_registry().unwrap();
    let control = |tokenizer: Option<&Path>| {
        spec(tmp.path(), tokenizer).with_control(WeightsSource::Dir(tmp.path().join("control")))
    };
    let generator = registry
        .load("sdxl_control", &control(Some(&tokenizer)))
        .expect("weight-free sdxl_control load");
    assert_prices_the_window_count(generator.as_ref());

    let unread = registry
        .load("sdxl_control", &control(None))
        .expect("weight-free sdxl_control load");
    for nag in inactive() {
        assert_eq!(price(unread.as_ref(), &request(&words(300), nag)), None);
    }
}
