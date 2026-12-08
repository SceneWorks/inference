use gen_core::{imageops::fit::FitMode, Conditioning, GenerationRequest, Image};
use gen_core_flux3::{
    layouts::{Layout, LayoutCompile, ReferenceBinding},
    references::{self, ReferenceOutputSize},
};
use serde_json::json;

fn request(mode: FitMode, rgba: bool) -> GenerationRequest {
    let pixels: Vec<u8> = (0..32)
        .flat_map(|_| {
            (0..64).flat_map(|x| {
                if rgba {
                    vec![x, 70, 90, 128]
                } else {
                    vec![x, 70, 90]
                }
            })
        })
        .collect();
    let mut req = GenerationRequest {
        width: 32,
        height: 32,
        conditioning: vec![if rgba {
            Conditioning::ReferenceRgba {
                image: gen_core::RgbaImage {
                    width: 64,
                    height: 32,
                    pixels,
                },
                strength: None,
            }
        } else {
            Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 32,
                    pixels,
                },
                strength: None,
            }
        }],
        ..Default::default()
    };
    req.extensions.flux3_mut().reference_fit = Some(mode);
    req.extensions.flux3_mut().reference_output = Some(ReferenceOutputSize {
        width: Some(32),
        height: Some(32),
    });
    req
}

#[test]
fn fit_is_identical_in_admission_ae_preparation_pup_and_source_coordinates() {
    for mode in [FitMode::Crop, FitMode::Pad] {
        let req = request(mode, false);
        let plan = references::request_plan(&req).unwrap().unwrap();
        assert_eq!(plan.geometry[0].source_size, (64, 32));
        assert_eq!(plan.output.canvas, (32, 32));
        let prepared = references::prepare_request(&req).unwrap().unwrap();
        assert_eq!(prepared.geometry, plan.geometry);
        assert_eq!(
            prepared
                .images
                .iter()
                .map(|i| (i.width, i.height))
                .collect::<Vec<_>>(),
            plan.canvases
        );
        let resource = plan.memory_resources().unwrap();
        assert_eq!(resource.prepared_canvases, plan.canvases);
        let pup = references::upsampler_input(&req).unwrap();
        match &pup.references[0] {
            gen_core_flux3::pup::ReferenceImage::Rgb8 {
                width,
                height,
                pixels,
            } => {
                assert_eq!((*width, *height), (32, 32));
                match mode {
                    FitMode::Crop => assert_eq!(&pixels[..3], &[16, 70, 90]),
                    FitMode::Pad => {
                        assert_eq!(&pixels[..32 * 8 * 3], vec![0; 32 * 8 * 3]);
                        assert!(pixels[32 * 8 * 3 + 1] > 0);
                    }
                }
            }
            _ => panic!("RGB reference changed carrier"),
        }
        let source = [0., 0.25, 1., 0.75];
        let layout = Layout::from_json(json!({"version":1,"boxes":[{"id":"x", "from":"ref_image_0", "src_bbox":source, "tgt_bbox":null}]})).unwrap();
        let compiled = layout
            .compile(
                &[ReferenceBinding::oriented("ref_image_0", (64, 32))],
                Some(&plan),
                &plan.output,
            )
            .unwrap();
        let expected = if mode == FitMode::Crop {
            [0., 0., 1., 1.]
        } else {
            [0.25, 0.25, 0.75, 0.75]
        };
        assert_eq!(compiled.boxes[0].src_bbox, Some(expected.to_vec()));
        assert_eq!(layout.to_json()["boxes"][0]["src_bbox"], json!(source));
    }
}

#[test]
fn rgba_pup_keeps_alpha_and_opaque_bars_while_ae_keeps_rgb_policy() {
    let req = request(FitMode::Pad, true);
    let pup = references::upsampler_input(&req).unwrap();
    match &pup.references[0] {
        gen_core_flux3::pup::ReferenceImage::Rgba8 {
            width,
            height,
            pixels,
        } => {
            assert_eq!((*width, *height), (32, 32));
            assert_eq!(&pixels[..4], &[0, 0, 0, 255]);
            assert_eq!(pixels[(32 * 16 + 16) * 4 + 3], 128);
        }
        _ => panic!("RGBA lost alpha"),
    }
    let prepared = references::prepare_request(&req).unwrap().unwrap();
    assert_eq!(
        prepared.images[0].pixels.len(),
        (prepared.images[0].width * prepared.images[0].height * 3) as usize
    );
}

#[test]
fn optional_output_axes_retain_original_canvas_and_output_crop() {
    for size in [
        ReferenceOutputSize::default(),
        ReferenceOutputSize {
            width: Some(96),
            height: None,
        },
        ReferenceOutputSize {
            width: None,
            height: Some(80),
        },
    ] {
        let original = references::plan(&[(2032, 64)], size).unwrap();
        for mode in [FitMode::Crop, FitMode::Pad] {
            let fitted = references::plan_with_fit(&[(2032, 64)], size, Some(mode)).unwrap();
            assert_eq!(fitted.output, original.output);
            assert_eq!(fitted.geometry[0].source_size, (2032, 64));
        }
    }
}

#[test]
fn fit_without_references_and_fit_on_another_family_are_refused() {
    let mut req = GenerationRequest::default();
    req.extensions.flux3_mut().reference_fit = Some(FitMode::Pad);
    assert!(references::request_plan(&req)
        .unwrap_err()
        .to_string()
        .contains("requires 1–10"));
    let caps = gen_core::Capabilities {
        min_size: 64,
        max_size: 4096,
        max_count: 8,
        ..Default::default()
    };
    assert!(caps.validate_request("other", &req).is_err());
}
