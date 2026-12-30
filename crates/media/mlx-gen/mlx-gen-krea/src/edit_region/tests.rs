use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use mlx_gen::array::is_materialized;
use mlx_gen::gen_core::{NagConfig, PagConfig};
use mlx_gen::sampler::{curated_sampler_names, run_flow_sampler};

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
    let mut image = picture(WIDTH, HEIGHT);
    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let at = (y * WIDTH as usize + x) * 3;
            image.pixels[at..at + 3].copy_from_slice(&[250, 20, 20]);
        }
    }
    image
}

/// The mean colour of every 8 px cell, in the first three of 16 latent channels.
fn encode(image: &Image) -> Result<Array> {
    let (width, height) = (image.width as usize, image.height as usize);
    let (columns, rows) = (width / 8, height / 8);
    let mut latent = vec![0.0f32; 16 * rows * columns];
    for (at, value) in image.pixels.iter().enumerate() {
        let (pixel, channel) = (at / 3, at % 3);
        let cell = pixel / width / 8 * columns + pixel % width / 8;
        latent[channel * rows * columns + cell] += f32::from(*value) / 255.0 / 64.0;
    }
    Ok(Array::from_slice(
        &latent,
        &[1, 16, rows as i32, columns as i32],
    ))
}

/// A stand-in for the transformer: a velocity that depends on the latent, the step and the scene's
/// clean latent, so a wrong crop, step or conditioning changes the result.
fn velocity(x: &Array, step: usize, scene: &Array) -> Result<Array> {
    let pull = subtract(
        multiply(x, Array::from_f32(0.7))?,
        multiply(scene, Array::from_f32(0.4))?,
    )?;
    Ok(subtract(&pull, Array::from_f32(-0.05 * step as f32))?)
}

/// What the model work saw during a render.
#[derive(Default)]
struct Seen {
    encoded: Vec<(u32, u32)>,
    /// The early predictions, in the order they were read.
    read: Vec<Array>,
    finished: Option<Array>,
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
    seed: u64,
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
            seed: 7,
        }
    }
}

type Rendered = Result<(Image, EditRegionReport)>;
type Condition<'a, C> = &'a dyn Fn(&Array, &[Array]) -> Result<C>;
type Velocity<'a, C> = &'a dyn Fn(&Array, f32, usize, Option<&C>) -> Result<Array>;

impl Case<'_> {
    fn whole_scene(&self) -> Array {
        encode(&fit_source(&self.sources[0], WIDTH, HEIGHT, resize_lanczos_u8).unwrap()).unwrap()
    }

    fn noise(&self) -> Array {
        crate::pipeline::init_noise(HEIGHT, WIDTH, self.seed).unwrap()
    }

    fn render_with<C>(
        &self,
        condition: Condition<'_, C>,
        velocity: Velocity<'_, C>,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> (Rendered, Seen) {
        let sources: Vec<&Image> = self.sources.iter().collect();
        let seen = RefCell::new(Seen::default());
        let encodings: RefCell<Vec<Array>> = RefCell::default();
        let cancel_in = |phase: &str| {
            if self.cancel_in == phase {
                self.cancel.cancel();
            }
        };
        let rendered = render_region(
            RegionRender {
                sources: &sources,
                source_latent: &self.whole_scene(),
                size: (WIDTH, HEIGHT),
                spec: self.spec,
                read_step: READ_STEP,
                sigmas: &SIGMAS,
                noise: self.noise(),
                seed: self.seed,
                sampler: self.sampler,
                cancel: &self.cancel,
                preview,
            },
            RegionModel {
                encode: &|image| {
                    cancel_in("encode");
                    seen.borrow_mut().encoded.push((image.width, image.height));
                    // Each encode has run, so a cancel was noticed, before the next one starts.
                    assert!(encodings.borrow().iter().all(is_materialized));
                    let latent = encode(image)?;
                    // As the VAE's is: a graph that has not run yet.
                    let latent = multiply(&latent, Array::from_f32(1.0))?;
                    assert!(!is_materialized(&latent));
                    encodings.borrow_mut().push(latent.clone());
                    Ok(latent)
                },
                decode_prediction: &|latent| {
                    cancel_in("detect");
                    assert!(
                        is_materialized(latent),
                        "the step ran before the decode began"
                    );
                    let mut seen = seen.borrow_mut();
                    seen.read.push(latent.clone());
                    let later = self.later_prediction.as_ref();
                    let later = later.filter(|_| seen.read.len() > 1);
                    Ok(later.unwrap_or(&self.prediction).clone())
                },
                decode_final: &|latent| {
                    mlx_gen::exec_policy::materialize(latent)?;
                    seen.borrow_mut().finished = Some(latent.clone());
                    let (height, width) =
                        (latent.shape()[2] as u32 * 8, latent.shape()[3] as u32 * 8);
                    Ok(Image {
                        width,
                        height,
                        pixels: vec![200; (width * height * 3) as usize],
                    })
                },
                condition,
                velocity,
            },
            on_progress,
        );
        (rendered, seen.into_inner())
    }

    /// Render with the stand-in, conditioned by the scene's latent.
    fn render(
        &self,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> (Rendered, Seen) {
        let whole = self.whole_scene();
        self.render_with(
            &|_, references| {
                assert_eq!(references.len(), self.sources.len());
                Ok(references[0].clone())
            },
            &|x, _, step, scene| velocity(x, step, scene.unwrap_or(&whole)),
            preview,
            on_progress,
        )
    }

    fn run(&self) -> (Rendered, Seen) {
        self.render(&PreviewSink::default(), &mut |_| {})
    }

    /// The ordinary denoise of `latent` over `sigmas`, which start at `first_step` of the edit.
    fn denoise(
        &self,
        latent: Array,
        sigmas: &[f32],
        first_step: usize,
        velocity: &dyn Fn(&Array, f32, usize) -> Result<Array>,
    ) -> Array {
        let solver = canonical_solver_or_euler(self.sampler);
        let mut evaluations = 0;
        let latent = run_flow_sampler(
            SamplerRun {
                sampler_name: self.sampler,
                sigmas,
                seed: self.seed,
                cancel: &self.cancel,
                on_progress: &mut |_| {},
            },
            TimestepConvention::Sigma,
            latent,
            |x, sigma| {
                let step = step_index_for_eval(solver, evaluations, sigmas.len() - 1);
                evaluations += 1;
                Ok(velocity(x, sigma, first_step + step)?.as_dtype(Dtype::Float32)?)
            },
        )
        .unwrap();
        mlx_gen::exec_policy::materialize(&latent).unwrap();
        latent
    }

    /// The stand-in's ordinary whole-frame edit over `sigmas`.
    fn whole_frame(&self, sigmas: &[f32]) -> Array {
        let scene = self.whole_scene();
        self.denoise(self.noise(), sigmas, 0, &|x, _, step| {
            velocity(x, step, &scene)
        })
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

    let source = &case.sources[0];
    assert_eq!((image.width, image.height), (WIDTH, HEIGHT));
    for (at, (got, want)) in image.pixels.iter().zip(&source.pixels).enumerate() {
        let (x, y) = (at / 3 % WIDTH as usize, at / 3 / WIDTH as usize);
        let inside = (bounds.x0..bounds.x1).contains(&x) && (bounds.y0..bounds.y1).contains(&y);
        assert!(inside || got == want, "({x}, {y}) lies outside the region");
    }
    assert_eq!(
        seen.encoded,
        [(bounds.width() as u32, bounds.height() as u32)]
    );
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
    let at_read = case.whole_frame(&SIGMAS[..=READ_STEP]);
    let scene = encode(&crop_image(&case.sources[0], &bounds).unwrap()).unwrap();
    let crop = crop_latent(&at_read, &bounds).unwrap();
    let expected = case.denoise(crop, &SIGMAS[READ_STEP..], READ_STEP, &|x, _, step| {
        velocity(x, step, &scene)
    });
    assert_eq!(
        seen.finished.unwrap().as_slice::<f32>(),
        expected.as_slice::<f32>()
    );
}

/// The same, through the transformer: the region keeps every guidance the edit asked for, and the
/// images of a batch, which share one plan, leave it as it was.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_region_steps_keep_the_edits_guidance() {
    let context = |tokens: i32, step: f32| {
        let values: Vec<f32> = (0..tokens * 8).map(|i| i as f32 * step - 0.2).collect();
        Array::from_slice(&values, &[1, tokens, 1, 8])
    };
    let contexts = [context(2, 0.025), context(1, -0.03)];
    let dit = crate::transformer::executable_test_fixture(Arc::new(AtomicUsize::new(0))).unwrap();
    let case = Case::default();
    let opts = TurboOptions {
        width: WIDTH,
        height: HEIGHT,
        steps: SIGMAS.len() - 1,
        seed: case.seed,
        sampler: None,
        scheduler: None,
        transformer_window_size: None,
        memory: Default::default(),
        provider_id: "krea_2_turbo_edit",
    };

    let mut finished: Vec<Vec<f32>> = Vec::new();
    for (guided, nag, pag) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, false, true),
    ] {
        let plan = |reference: Array| {
            let negative = (guided || nag).then_some(&contexts[1]);
            let mut plan =
                EditPlan::for_test(&dit, &contexts[0], negative, vec![reference]).unwrap();
            plan.sigmas = Some(SIGMAS.to_vec());
            plan.nag = nag.then(|| NagConfig {
                negative_prompt: "blurry".into(),
                ..Default::default()
            });
            plan.pag = pag.then(|| {
                crate::model::turbo_pag_capability()
                    .resolve(Some(&PagConfig {
                        scale: 1.2,
                        // The fixture has two blocks; the shipped default is block 14.
                        layers: Some(vec![1]),
                        ..Default::default()
                    }))
                    .unwrap()
            });
            plan
        };
        let velocity = |plan: &EditPlan, x: &Array, sigma: f32, step: usize| {
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                x,
                &Array::from_slice(&[sigma], &[1]),
                plan,
                if guided { 3.0 } else { 0.0 },
                PagStep::for_step(plan.pag.as_ref(), step, SIGMAS.len() - 1),
                None,
                opts.attention_plan(&case.cancel),
            )
        };
        let whole = plan(case.whole_scene());
        let render = |case: &Case<'_>| {
            let (rendered, seen) = case.render_with(
                &|latent, references| whole.for_region(&dit, latent, references),
                &|x, sigma, step, region| velocity(region.unwrap_or(&whole), x, sigma, step),
                &PreviewSink::default(),
                &mut |_| {},
            );
            let latent = seen.finished.unwrap().as_slice::<f32>().to_vec();
            (region(rendered.unwrap().1), latent)
        };
        let (bounds, latent) = render(&case);

        let at_read = case.denoise(case.noise(), &SIGMAS[..=READ_STEP], 0, &|x, sigma, step| {
            velocity(&whole, x, sigma, step)
        });
        let cropped = plan(encode(&crop_image(&case.sources[0], &bounds).unwrap()).unwrap());
        let crop = crop_latent(&at_read, &bounds).unwrap();
        let rest = &SIGMAS[READ_STEP..];
        let expected = case.denoise(crop, rest, READ_STEP, &|x, sigma, step| {
            velocity(&cropped, x, sigma, step)
        });
        // Exactly equal: the guidances move this small fixture by less than 1e-4.
        assert_eq!(
            latent,
            expected.as_slice::<f32>(),
            "cfg {guided} nag {nag} pag {pag}"
        );
        for other in &finished {
            assert_ne!(
                &latent, other,
                "cfg {guided} nag {nag} pag {pag} had no effect"
            );
        }

        let elsewhere = Case {
            prediction: painted(ELSEWHERE),
            seed: case.seed + 1,
            ..Case::default()
        };
        assert_ne!(render(&elsewhere).0, bounds);
        assert_eq!(render(&case), (bounds, latent.clone()));
        finished.push(latent);
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED edit_region::tests::the_region_steps_keep_the_edits_guidance");
}

/// Each image of a batch finds its own region, and one leaves nothing behind for the next.
#[test]
fn each_image_of_a_batch_finds_its_own_region() {
    let first = Case::default();
    let second = Case {
        seed: first.seed + 1,
        prediction: painted(ELSEWHERE),
        ..Case::default()
    };
    let render = |case: &Case<'_>| {
        let (rendered, seen) = case.run();
        let latent = seen.finished.unwrap().as_slice::<f32>().to_vec();
        (region(rendered.unwrap().1), latent)
    };
    let batch = [render(&first), render(&second)];
    assert_ne!(batch[0].0, batch[1].0);
    assert!(batch[1].0.x0 <= ELSEWHERE.x0 && batch[1].0.x1 >= ELSEWHERE.x1);
    assert_eq!(batch[0], render(&first));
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
        let read = case.whole_frame(&ends_there);
        assert_eq!(seen.read.len(), 2);
        for (a, b) in seen.read[1]
            .as_slice::<f32>()
            .iter()
            .zip(read.as_slice::<f32>())
        {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        let bounds = region(Case::default().run().0.unwrap().1);
        let at_read = case.whole_frame(&SIGMAS[..=second]);
        let scene = encode(&crop_image(&case.sources[0], &bounds).unwrap()).unwrap();
        let crop = crop_latent(&at_read, &bounds).unwrap();
        let expected = case.denoise(crop, &SIGMAS[second..], second, &|x, _, step| {
            velocity(x, step, &scene)
        });
        assert_eq!(
            seen.finished.unwrap().as_slice::<f32>(),
            expected.as_slice::<f32>()
        );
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
        let expected = none.whole_frame(&SIGMAS);
        assert_eq!(
            seen.finished.unwrap().as_slice::<f32>(),
            expected.as_slice::<f32>(),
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
    let (rendered, _) = large.run();
    let EditRegionReport::WholeFrame {
        reason: WholeFrameReason::RegionTooLarge,
        frame_share: Some(share),
    } = rendered.unwrap().1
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
        seen.finished.unwrap()
    };
    for sampler in curated_sampler_names() {
        let latent = finish(sampler);
        assert!(latent.as_slice::<f32>().iter().all(|v| v.is_finite()));
        // The stochastic multistep solver has both histories a repeat could disturb.
        if sampler == "dpmpp_2m_sde" {
            let again = finish(sampler);
            assert_eq!(latent.as_slice::<f32>(), again.as_slice::<f32>());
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
        let expected = case.whole_frame(&[SIGMAS[0], SIGMAS[1], 0.0]);
        let read = &seen.read[0];
        for (a, b) in read
            .as_slice::<f32>()
            .iter()
            .zip(expected.as_slice::<f32>())
        {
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
        assert!(matches!(rendered, Err(Error::Canceled)), "{cancel_in}");
        assert!(seen.finished.is_none());
        // Two references are due; a cancel during the first encode skips the second.
        assert_eq!(seen.encoded.len(), usize::from(cancel_in == "encode"));
    }
    let case = Case::default();
    let cancel = case.cancel.clone();
    let (rendered, seen) = case.render(&PreviewSink::default(), &mut |progress| {
        if matches!(progress, Progress::Step { current: 4, .. }) {
            cancel.cancel();
        }
    });
    assert!(matches!(rendered, Err(Error::Canceled)));
    assert!(!seen.encoded.is_empty() && seen.finished.is_none());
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
            assert_eq!(latent.shape(), [1, 16, HEIGHT as i32 / 8, WIDTH as i32 / 8]);
        }
        assert_eq!(seen.encoded.len(), encodes, "{report:?}");
        for (width, height) in seen.encoded {
            assert!(width <= WIDTH && height <= HEIGHT, "{width}x{height}");
        }
        let finished = seen.finished.unwrap();
        let sides = finished.shape();
        assert!(sides[2] <= HEIGHT as i32 / 8 && sides[3] <= WIDTH as i32 / 8);
    }
}

#[test]
fn a_cropped_latent_goes_back_where_it_came_from() {
    let values: Vec<f32> = (0..16 * 8 * 10).map(|v| v as f32).collect();
    let frame = Array::from_slice(&values, &[1, 16, 8, 10]);
    for (x0, y0, x1, y1) in [(16, 16, 48, 32), (0, 0, 80, 64), (0, 32, 32, 64)] {
        let bounds = RegionBox { x0, y0, x1, y1 };
        let crop = crop_latent(&frame, &bounds).unwrap();
        let back = place_latent(&frame, &crop, &bounds).unwrap();
        assert_eq!(
            mlx_gen::array::contiguous(&back).unwrap().as_slice::<f32>(),
            values
        );
        let blank = place_latent(&frame, &Array::zeros::<f32>(crop.shape()).unwrap(), &bounds);
        let blank = mlx_gen::array::contiguous(&blank.unwrap()).unwrap();
        let zeros = blank
            .as_slice::<f32>()
            .iter()
            .filter(|v| **v == 0.0)
            .count();
        assert!(zeros >= crop.size() && zeros <= crop.size() + 1);
    }
}

#[test]
fn only_the_edit_routes_accept_the_region_option() {
    use crate::model::{
        descriptor, edit_descriptor, raw_descriptor, turbo_edit_descriptor, validate_request,
    };
    use mlx_gen::gen_core::{Conditioning, GenerationRequest};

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
    for route in [edit_descriptor(), turbo_edit_descriptor()] {
        validate_request(&route, &accepted).unwrap();
        let refused = request(EditRegionSpec {
            read_after: 1.5,
            ..Default::default()
        });
        let error = validate_request(&route, &refused).unwrap_err().to_string();
        assert!(error.contains("edit_region.read_after"), "{error}");
    }
    for route in [descriptor(), raw_descriptor()] {
        let error = validate_request(&route, &accepted).unwrap_err().to_string();
        assert!(error.contains("edit_region is not supported"), "{error}");
    }
}
