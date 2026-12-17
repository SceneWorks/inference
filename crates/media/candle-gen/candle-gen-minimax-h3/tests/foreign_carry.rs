use candle_gen::gen_core::ltx_continuity::{LtxCarryCapture, LtxCarrySink, LtxContinuity};
use candle_gen::gen_core::{Error, FamilyExtensionKind, GenerationRequest};

#[test]
fn real_h3_video_descriptor_refuses_ltx_native_continuity() {
    let descriptor = candle_gen_minimax_h3::model::descriptor();
    let mut request = GenerationRequest {
        prompt: "A continuous shot of a person walking through a gallery.".into(),
        width: 384,
        height: 256,
        frames: Some(124),
        fps: Some(24),
        ..Default::default()
    };
    assert!(descriptor
        .capabilities
        .supports_family_extension(FamilyExtensionKind::H3Continuity));
    descriptor
        .capabilities
        .validate_request(descriptor.id, &request)
        .expect("H3 capability floor accepts the baseline request");

    request.extensions.ltx_mut().continuity = Some(LtxContinuity {
        capture: Some(LtxCarryCapture {
            tail_frames: 25,
            head_frames: None,
            sink: LtxCarrySink::new(|_| panic!("capability validation emitted LTX state")),
        }),
        ..Default::default()
    });
    assert!(matches!(
        descriptor.capabilities.validate_request(descriptor.id, &request),
        Err(Error::Unsupported(message)) if message.contains("native LTX continuity requires an LTX-2.3 video provider")
    ));
}
