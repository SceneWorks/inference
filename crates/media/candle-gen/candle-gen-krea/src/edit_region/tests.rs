use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::{curated_sampler_names, run_flow_sampler};

use super::*;

const WIDTH: u32 = 448;
const HEIGHT: u32 = 384;
const SIGMAS: [f32; 6] = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
const READ_STEP: usize = 2;
/// The square the early prediction shows as changed.
const EDIT: RegionBox = RegionBox {
    x0: 168,
    y0: 140,
    x1: 232,
    y1: 220,
};
/// The square a second image of a batch changes.
const ELSEWHERE: RegionBox = RegionBox {
    x0: 16,
    y0: 24,
    x1: 80,
    y1: 96,
};

fn picture(width: u32, height: u32) -> Image {
    let pixels = (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| [x, y, x + y].map(|v| (60 + v / 8) as u8)))
        .collect();
    Image {
        width,
        height,
        pixels,
    }
}

fn painted(bounds: RegionBox) -> Image {
    painted_over(picture(WIDTH, HEIGHT), bounds)
}

fn painted_over(mut image: Image, bounds: RegionBox) -> Image {
    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let at = (y * WIDTH as usize + x) * 3;
            image.pixels[at..at + 3].copy_from_slice(&[250, 20, 20]);
        }
    }
    image
}

/// The mean colour of every 8 px cell, in the first three of 16 latent channels.
fn encode(image: &Image) -> Result<Tensor> {
    let (width, height) = (image.width as usize, image.height as usize);
    let (columns, rows) = (width / 8, height / 8);
    let mut latent = vec![0.0f32; 16 * rows * columns];
    for (at, value) in image.pixels.iter().enumerate() {
        let (pixel, channel) = (at / 3, at % 3);
        let cell = pixel / width / 8 * columns + pixel % width / 8;
        latent[channel * rows * columns + cell] += f32::from(*value) / 255.0 / 64.0;
    }
    Ok(Tensor::from_vec(
        latent,
        (1, 16, rows, columns),
        &Device::Cpu,
    )?)
}

fn values(latent: &Tensor) -> Vec<f32> {
    latent.flatten_all().unwrap().to_vec1().unwrap()
}

fn noise() -> Tensor {
    crate::pipeline::init_noise(HEIGHT, WIDTH, 7, &Device::Cpu).unwrap()
}

/// A stand-in for the transformer: a velocity that depends on the latent, the step and the scene's
/// clean latent, so a wrong crop, step or conditioning changes the result.
fn velocity(x: &Tensor, step: usize, scene: &Tensor) -> Result<Tensor> {
    Ok((((x * 0.7)? - (scene * 0.4)?)? + 0.05 * step as f64)?)
}

/// What the model work saw during a render.
#[derive(Default)]
struct Seen {
    encoded: Vec<(u32, u32)>,
    /// The early predictions, in the order they were read.
    read: Vec<Tensor>,
    finished: Option<Tensor>,
    conditioned: Option<(u32, u32)>,
}

struct Case<'a> {
    prediction: Image,
    /// What the second read sees, when it differs from the first.
    later_prediction: Option<Image>,
    sources: Vec<Image>,
    sampler: Option<&'a str>,
    spec: EditRegionSpec,
    cancel: CancelFlag,
    cancel_in: &'a str,
}

impl Default for Case<'_> {
    fn default() -> Self {
        Self {
            prediction: painted(EDIT),
            later_prediction: None,
            sources: vec![picture(WIDTH, HEIGHT)],
            sampler: None,
            spec: EditRegionSpec::default(),
            cancel: CancelFlag::new(),
            cancel_in: "",
        }
    }
}

type Rendered = Result<(Image, EditRegionReport)>;

impl Case<'_> {
    fn whole_scene(&self) -> Tensor {
        encode(&fit_source(&self.sources[0], WIDTH, HEIGHT, resize_bicubic_u8).unwrap()).unwrap()
    }

    fn render(
        &self,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> (Rendered, Seen) {
        let whole = self.whole_scene();
        let seen = RefCell::new(Seen::default());
        let last_step = Cell::new(0);
        let cancel_in = |phase: &str| {
            if self.cancel_in == phase {
                self.cancel.cancel();
            }
        };
        let rendered = render_region(
            RegionRender {
                sources: &self.sources,
                source_latent: &whole,
                size: (WIDTH, HEIGHT),
                spec: self.spec,
                read_step: READ_STEP,
                sigmas: &SIGMAS,
                noise: noise(),
                seed: 7,
                sampler: self.sampler,
                cancel: &self.cancel,
                preview,
            },
            RegionModel {
                encode: &|image| {
                    cancel_in("encode");
                    seen.borrow_mut().encoded.push((image.width, image.height));
                    encode(image)
                },
                decode: &|latent| {
                    let mut seen = seen.borrow_mut();
                    if last_step.get() + 2 < SIGMAS.len() {
                        cancel_in("detect");
                        seen.read.push(latent.clone());
                        let later = self.later_prediction.as_ref();
                        let later = later.filter(|_| seen.read.len() > 1);
                        return Ok(later.unwrap_or(&self.prediction).clone());
                    }
                    seen.finished = Some(latent.clone());
                    let (_, _, rows, columns) = latent.dims4()?;
                    Ok(Image {
                        width: columns as u32 * 8,
                        height: rows as u32 * 8,
                        pixels: vec![200; rows * columns * 64 * 3],
                    })
                },
                condition: &|size, references| {
                    seen.borrow_mut().conditioned = Some(size);
                    assert_eq!(references.len(), self.sources.len());
                    Ok(references[0].clone())
                },
                velocity: &|x, _, step, region| {
                    last_step.set(step);
                    velocity(x, step, region.unwrap_or(&whole))
                },
            },
            on_progress,
        );
        (rendered, seen.into_inner())
    }

    fn run(&self) -> (Rendered, Seen) {
        self.render(&PreviewSink::default(), &mut |_| {})
    }

    /// The ordinary denoise of `latent` over `sigmas`, which start at `first_step` of the edit.
    fn denoise(&self, latent: Tensor, sigmas: &[f32], first_step: usize, scene: &Tensor) -> Tensor {
        let solver = canonical_solver_or_euler(self.sampler);
        let mut evaluations = 0;
        run_flow_sampler(
            self.sampler,
            TimestepConvention::Sigma,
            sigmas,
            latent,
            7,
            &self.cancel,
            &mut |_| {},
            None,
            |x, _| {
                let step = step_index_for_eval(solver, evaluations, sigmas.len() - 1);
                evaluations += 1;
                velocity(x, first_step + step, scene)
            },
        )
        .unwrap()
    }
}

fn region(report: EditRegionReport) -> RegionBox {
    let EditRegionReport::Region {
        x,
        y,
        width,
        height,
        frame_share,
        read_after_steps,
    } = report
    else {
        panic!("expected a region, got {report:?}");
    };
    assert_eq!(read_after_steps as usize, READ_STEP);
    let share = (width * height) as f32 / (WIDTH * HEIGHT) as f32;
    assert!((frame_share - share).abs() < 1e-6);
    RegionBox {
        x0: x as usize,
        y0: y as usize,
        x1: (x + width) as usize,
        y1: (y + height) as usize,
    }
}

#[test]
fn a_local_edit_finishes_on_its_region_and_leaves_the_rest_of_the_source() {
    let case = Case::default();
    let (rendered, seen) = case.run();
    let (image, report) = rendered.unwrap();
    let bounds = region(report);
    assert!(bounds.x0 <= EDIT.x0 && bounds.y0 <= EDIT.y0);
    assert!(bounds.x1 >= EDIT.x1 && bounds.y1 >= EDIT.y1);

    assert_eq!((image.width, image.height), (WIDTH, HEIGHT));
    for (at, (got, want)) in image.pixels.iter().zip(&case.sources[0].pixels).enumerate() {
        let (x, y) = (at / 3 % WIDTH as usize, at / 3 / WIDTH as usize);
        let inside = (bounds.x0..bounds.x1).contains(&x) && (bounds.y0..bounds.y1).contains(&y);
        assert!(inside || got == want, "({x}, {y}) lies outside the region");
    }
    let size = (bounds.width() as u32, bounds.height() as u32);
    assert_eq!(seen.encoded, [size]);
    assert_eq!(seen.conditioned, Some(size));
}

/// A source of another size is kept exactly as the whole-frame edit encodes it.
#[test]
fn the_kept_pixels_are_the_ones_the_model_saw() {
    let mut source = picture(700, 520);
    for (at, value) in source.pixels.iter_mut().enumerate() {
        *value = value.wrapping_add((at * 37 % 61) as u8);
    }
    let encoded = crate::pipeline::image_to_pixels(&source, WIDTH, HEIGHT, &Device::Cpu).unwrap();
    let seen = values(&encoded.squeeze(0).unwrap().permute((1, 2, 0)).unwrap());
    let seen: Vec<u8> = seen
        .iter()
        .map(|v| ((v + 1.0) * 127.5).round() as u8)
        .collect();
    let case = Case {
        prediction: painted_over(
            Image {
                width: WIDTH,
                height: HEIGHT,
                pixels: seen.clone(),
            },
            EDIT,
        ),
        sources: vec![source],
        ..Case::default()
    };
    let (image, report) = case.run().0.unwrap();
    let bounds = region(report);
    for (at, (got, want)) in image.pixels.iter().zip(&seen).enumerate() {
        let (x, y) = (at / 3 % WIDTH as usize, at / 3 / WIDTH as usize);
        let inside = (bounds.x0..bounds.x1).contains(&x) && (bounds.y0..bounds.y1).contains(&y);
        assert!(inside || got == want, "({x}, {y}): {got} vs {want}");
    }
}

/// Each image of a batch finds its own region, and one leaves nothing behind for the next.
#[test]
fn each_image_of_a_batch_finds_its_own_region() {
    let first = Case::default();
    let second = Case {
        prediction: painted(ELSEWHERE),
        ..Case::default()
    };
    let render = |case: &Case<'_>| {
        let (rendered, seen) = case.run();
        let latent = values(seen.finished.as_ref().unwrap());
        (region(rendered.unwrap().1), latent)
    };
    let batch = [render(&first), render(&second)];
    assert_ne!(batch[0].0, batch[1].0);
    assert!(batch[1].0.x0 <= ELSEWHERE.x0 && batch[1].0.x1 >= ELSEWHERE.x1);
    assert_eq!(batch[0], render(&first));
}

#[test]
fn the_second_reference_keeps_its_shape_on_the_region() {
    let case = Case {
        sources: vec![picture(WIDTH, HEIGHT), picture(300, 900)],
        ..Case::default()
    };
    let (rendered, seen) = case.run();
    let bounds = region(rendered.unwrap().1);
    let (width, height) = (bounds.width() as u32, bounds.height() as u32);
    assert_ne!(width, height);
    let [scene, other] = seen.encoded[..] else {
        panic!("expected two references, got {:?}", seen.encoded);
    };
    assert_eq!(scene, (width, height));
    assert_eq!(other.1, height);
    let stretch = f64::from(other.0) / f64::from(other.1) * 3.0;
    assert!((0.85..=1.0).contains(&stretch), "{other:?}");
}

/// The region steps are the ordinary denoise of the cropped latent, over the rest of the original
/// schedule and step numbers, with the region's own scene.
#[test]
fn the_region_steps_continue_the_edit_on_the_crop() {
    let case = Case::default();
    let (rendered, seen) = case.run();
    let bounds = region(rendered.unwrap().1);
    let at_read = case.denoise(noise(), &SIGMAS[..=READ_STEP], 0, &case.whole_scene());
    let scene = encode(&crop_image(&case.sources[0], &bounds).unwrap()).unwrap();
    let crop = crop_latent(&at_read, &bounds).unwrap();
    let expected = case.denoise(crop, &SIGMAS[READ_STEP..], READ_STEP, &scene);
    assert_eq!(values(seen.finished.as_ref().unwrap()), values(&expected));
}

#[test]
fn edits_that_cannot_be_split_say_why() {
    use WholeFrameReason::{DecoderChangesSize, TooFewSteps};
    let read = |steps| EditRegionSpec::default().read_step(steps);
    assert_eq!(splittable(false, read(8)), Ok(2));
    assert_eq!(splittable(false, read(2)), Ok(1));
    assert_eq!(splittable(false, read(1)), Err(TooFewSteps));
    assert_eq!(splittable(true, read(8)), Err(DecoderChangesSize));
}

/// A first read that sees the whole frame change is not the last word: the edit goes on whole-frame
/// and finishes on the region a later prediction shows.
#[test]
fn a_region_too_large_at_first_is_read_again() {
    let whole = RegionBox {
        x0: 0,
        y0: 0,
        x1: WIDTH as usize,
        y1: HEIGHT as usize,
    };
    for first in [painted(whole), picture(WIDTH, HEIGHT)] {
        let case = Case {
            prediction: first,
            later_prediction: Some(painted(EDIT)),
            ..Case::default()
        };
        let (rendered, seen) = case.run();
        let EditRegionReport::Region {
            read_after_steps, ..
        } = rendered.unwrap().1
        else {
            panic!("the second read shows a region");
        };
        let second = READ_STEP + 1;
        assert_eq!(read_after_steps as usize, second);
        let ends_there = [&SIGMAS[..second], &[0.0]].concat();
        let read = case.denoise(noise(), &ends_there, 0, &case.whole_scene());
        assert_eq!(seen.read.len(), 2);
        for (a, b) in values(&seen.read[1]).iter().zip(values(&read)) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        let bounds = region(Case::default().run().0.unwrap().1);
        let at_read = case.denoise(noise(), &SIGMAS[..=second], 0, &case.whole_scene());
        let scene = encode(&crop_image(&case.sources[0], &bounds).unwrap()).unwrap();
        let crop = crop_latent(&at_read, &bounds).unwrap();
        let expected = case.denoise(crop, &SIGMAS[second..], second, &scene);
        assert_eq!(values(seen.finished.as_ref().unwrap()), values(&expected));
    }
}

/// Falling back costs two reads, not a different picture: the trajectory is the ordinary edit's.
#[test]
fn without_a_usable_region_every_sampler_finishes_the_ordinary_edit() {
    for sampler in curated_sampler_names() {
        let none = Case {
            prediction: picture(WIDTH, HEIGHT),
            sampler: Some(sampler),
            ..Case::default()
        };
        let (rendered, seen) = none.run();
        assert_eq!(
            rendered.unwrap().1,
            EditRegionReport::WholeFrame {
                reason: WholeFrameReason::NoRegionFound,
                frame_share: None,
            }
        );
        assert!(seen.encoded.is_empty());
        assert_eq!(seen.read.len(), 2);
        let expected = none.denoise(noise(), &SIGMAS, 0, &none.whole_scene());
        assert_eq!(
            values(seen.finished.as_ref().unwrap()),
            values(&expected),
            "{sampler}"
        );
    }
    let large = Case {
        spec: EditRegionSpec {
            max_share: 0.1,
            ..Default::default()
        },
        ..Case::default()
    };
    let EditRegionReport::WholeFrame {
        reason: WholeFrameReason::RegionTooLarge,
        frame_share: Some(share),
    } = large.run().0.unwrap().1
    else {
        panic!("a region above the allowed share must finish whole-frame");
    };
    assert!(share > 0.1);
}

#[test]
fn every_sampler_finishes_a_region_and_repeats_itself() {
    let finish = |sampler| {
        let case = Case {
            sampler: Some(sampler),
            ..Case::default()
        };
        let (rendered, seen) = case.run();
        region(rendered.unwrap().1);
        values(seen.finished.as_ref().unwrap())
    };
    for sampler in curated_sampler_names() {
        let latent = finish(sampler);
        assert!(latent.iter().all(|v| v.is_finite()), "{sampler}");
        // The stochastic multistep solver has both histories a repeat could disturb.
        if sampler == "dpmpp_2m_sde" {
            assert_eq!(latent, finish(sampler));
        }
    }
}

/// The region is read from the clean prediction of the last whole-frame step. A schedule that ends
/// there lands on that same prediction.
#[test]
fn the_region_is_read_from_the_last_whole_frame_prediction() {
    for sampler in ["euler", "heun"] {
        let case = Case {
            sampler: Some(sampler),
            ..Case::default()
        };
        let (_, seen) = case.run();
        let ends_there = [SIGMAS[0], SIGMAS[1], 0.0];
        let expected = case.denoise(noise(), &ends_there, 0, &case.whole_scene());
        for (a, b) in values(&seen.read[0]).iter().zip(values(&expected)) {
            assert!((a - b).abs() < 1e-4, "{sampler}: {a} vs {b}");
        }
    }
}

#[test]
fn progress_and_previews_run_once_through_the_whole_edit() {
    let frames = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&frames);
    let sink = PreviewSink::new(move |frame| captured.lock().unwrap().push(frame));
    let mut steps = Vec::new();
    let (rendered, _) = Case::default().render(&sink, &mut |progress| {
        if let Progress::Step { current, total } = progress {
            steps.push((current, total));
        }
    });
    region(rendered.unwrap().1);
    assert_eq!(steps, [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
    let sizes: Vec<(u32, u32)> = frames
        .lock()
        .unwrap()
        .iter()
        .map(|frame| (frame.image.width, frame.image.height))
        .collect();
    assert_eq!(sizes.len(), 5);
    assert!(sizes.iter().all(|size| *size == sizes[0]), "{sizes:?}");
}

#[test]
fn cancel_stops_detection_encoding_and_the_region_steps() {
    for cancel_in in ["detect", "encode"] {
        let case = Case {
            sources: vec![picture(WIDTH, HEIGHT), picture(300, 900)],
            cancel_in,
            ..Case::default()
        };
        let (rendered, seen) = case.run();
        assert!(
            matches!(rendered, Err(CandleError::Canceled)),
            "{cancel_in}"
        );
        assert!(seen.finished.is_none());
        // Two references are due; a cancel during the first encode skips the second.
        assert_eq!(seen.encoded.len(), usize::from(cancel_in == "encode"));
    }
    let case = Case::default();
    let (rendered, seen) = case.render(&PreviewSink::default(), &mut |progress| {
        if matches!(progress, Progress::Step { current: 4, .. }) {
            case.cancel.cancel();
        }
    });
    assert!(matches!(rendered, Err(CandleError::Canceled)));
    assert!(!seen.encoded.is_empty() && seen.finished.is_none());
}

/// The codec tiles a 2048-pixel frame by itself but not a 1536-pixel crop of it.
#[test]
fn a_crop_decodes_with_the_frames_tiling() {
    assert_eq!(decode_tile((1024, 1024)), None);
    assert_eq!(decode_tile((1536, 1536)), None);
    assert_eq!(decode_tile((1552, 1024)), Some((512, 128)));
    assert_eq!(decode_tile((1024, 2048)), Some((512, 128)));
}

/// What the memory estimate rests on: the ordinary edit already encodes its references and decodes
/// its result at the whole frame with the transformer loaded, and a region edit repeats that work at
/// the same size or smaller, however large its region and however often it reads it.
#[test]
fn no_picture_is_larger_than_the_ordinary_edits() {
    let nearly_all = RegionBox {
        x0: 24,
        y0: 24,
        x1: WIDTH as usize - 40,
        y1: HEIGHT as usize - 40,
    };
    for (max_share, reads, encodes) in [(1.0, 1, 2), (0.5, 2, 0)] {
        let case = Case {
            prediction: painted(nearly_all),
            sources: vec![picture(WIDTH, HEIGHT), picture(900, 700)],
            spec: EditRegionSpec {
                max_share,
                ..EditRegionSpec::default()
            },
            ..Case::default()
        };
        let (rendered, seen) = case.run();
        let (_, report) = rendered.unwrap();
        assert_eq!(seen.read.len(), reads, "{report:?}");
        for latent in &seen.read {
            assert_eq!(
                latent.dims(),
                [1, 16, HEIGHT as usize / 8, WIDTH as usize / 8]
            );
        }
        assert_eq!(seen.encoded.len(), encodes, "{report:?}");
        for (width, height) in seen.encoded {
            assert!(width <= WIDTH && height <= HEIGHT, "{width}x{height}");
        }
        let finished = seen.finished.unwrap();
        let sides = finished.dims();
        assert!(sides[2] <= HEIGHT as usize / 8 && sides[3] <= WIDTH as usize / 8);
    }
}

#[test]
fn a_cropped_latent_goes_back_where_it_came_from() {
    let frame = Tensor::arange(1f32, (16 * 8 * 10 + 1) as f32, &Device::Cpu)
        .unwrap()
        .reshape((1, 16, 8, 10))
        .unwrap();
    for (x0, y0, x1, y1) in [(16, 16, 48, 32), (0, 0, 80, 64), (0, 32, 32, 64)] {
        let bounds = RegionBox { x0, y0, x1, y1 };
        let crop = crop_latent(&frame, &bounds).unwrap();
        let back = place_latent(&frame, &crop, &bounds).unwrap();
        assert_eq!(values(&back), values(&frame));
        let blank = place_latent(&frame, &crop.zeros_like().unwrap(), &bounds).unwrap();
        let zeros = values(&blank).iter().filter(|v| **v == 0.0).count();
        assert_eq!(zeros, crop.elem_count());
    }
}

#[test]
fn only_the_edit_routes_accept_the_region_option() {
    use candle_gen::gen_core::{Conditioning, GenerationRequest};

    let request = |spec: EditRegionSpec| {
        let mut request = GenerationRequest {
            prompt: "make the car red".into(),
            width: 1024,
            height: 1024,
            count: 1,
            conditioning: vec![Conditioning::Reference {
                image: picture(64, 64),
                strength: None,
            }],
            ..Default::default()
        };
        request.features.edit_region = Some(spec);
        request
    };
    let accepted = request(EditRegionSpec::default());
    for route in [crate::edit_descriptor(), crate::turbo_edit_descriptor()] {
        crate::validate_krea_request(&route, &accepted).unwrap();
        let refused = request(EditRegionSpec {
            read_after: 1.5,
            ..Default::default()
        });
        let error = crate::validate_krea_request(&route, &refused)
            .unwrap_err()
            .to_string();
        assert!(error.contains("edit_region.read_after"), "{error}");
    }
    for route in [crate::descriptor(), crate::raw_descriptor()] {
        let error = crate::validate_krea_request(&route, &accepted)
            .unwrap_err()
            .to_string();
        assert!(error.contains("edit_region is not supported"), "{error}");
    }
}

/// Conditioning rebuilt for a region from the whole-frame edit's own text equals conditioning made
/// for that region from the start, under every guidance an edit can ask for.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn region_conditioning_keeps_the_edits_guidance() {
    use crate::pipeline::{edit_region_conditioning, edit_velocity, EditConditioning, PagStep};
    use candle_gen::gen_core::NagConfig;

    let tmp = tempfile::tempdir().unwrap();
    let (dit, cfg) = crate::testfix::tiny_transformer(&tmp);
    let latent =
        |rows: usize, columns: usize| (crate::testfix::rnd(&[1, 4, rows, columns]) * 20.0).unwrap();
    let context =
        |tokens: usize| crate::testfix::rnd(&[1, tokens, cfg.num_text_layers, cfg.text_hidden_dim]);
    let contexts = [context(3), context(2)];
    let whole_references = [latent(8, 8), latent(8, 8)];
    let references = [latent(4, 6), latent(4, 6)];
    let (x, size) = (latent(4, 6), (48, 32));
    let config = NagConfig {
        negative_prompt: "blurry".into(),
        ..Default::default()
    };
    let cancel = CancelFlag::new();

    let mut velocities: Vec<Vec<f32>> = Vec::new();
    for (guided, nag, pag) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, false, true),
    ] {
        let nag = nag.then_some(&config);
        let prepare = |references: &[Tensor], (width, height): (u32, u32)| {
            let positive = dit
                .prepare_edit_conditioning(&contexts[0], references, width, height)
                .unwrap();
            let negative_references = if nag.is_some() { &[] } else { references };
            let negative = (guided || nag.is_some()).then(|| {
                dit.prepare_edit_conditioning(&contexts[1], negative_references, width, height)
                    .unwrap()
            });
            (positive, negative)
        };
        let velocity = |conditioning: &EditConditioning| {
            let pag = pag.then_some(PagStep {
                scale: 1.2,
                layers: &[0],
            });
            values(&edit_velocity(&dit, &x, 0.5, conditioning, 3.0, pag, &cancel).unwrap())
        };
        let (positive, negative) = prepare(&references, size);
        let expected = velocity(&positive.bind_negative(negative, nag).unwrap());

        let (whole, whole_negative) = prepare(&whole_references, (64, 64));
        let whole = (&whole, whole_negative.as_ref());
        let rebuilt = edit_region_conditioning(&dit, whole, nag, size, &references).unwrap();
        let got = velocity(&rebuilt);
        assert_eq!(
            got,
            expected,
            "cfg {guided} nag {} pag {pag}",
            nag.is_some()
        );
        assert!(!velocities.contains(&got), "a guidance had no effect");
        velocities.push(got);

        // A second reference smaller than the region runs too, and is refused when it is larger.
        let smaller = [references[0].clone(), latent(4, 2)];
        let fitted = edit_region_conditioning(&dit, whole, nag, size, &smaller).unwrap();
        assert!(velocity(&fitted).iter().all(|v| v.is_finite()));
        let larger = [references[0].clone(), latent(6, 6)];
        assert!(edit_region_conditioning(&dit, whole, nag, size, &larger).is_err());
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED edit_region::tests::region_conditioning_keeps_the_edits_guidance");
}
