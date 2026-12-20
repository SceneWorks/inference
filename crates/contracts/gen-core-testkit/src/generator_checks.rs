//! `Generator` conformance checks: validate honesty, alpha output, progress, cancellation, seeding, CFG-off, the component load gate and the whole-suite `conformance` runner.

use super::*;

/// The lax `Progress::Step` monotonicity contract used by the captioner conformance checks (6942;
/// the text-LLM checks left with sc-7189): at least one step; a constant non-zero `total`; a
/// strictly-increasing `current` in
/// `1..=total`. `id` labels the model, `op` the emitting method (e.g. `"caption()"`) for the
/// no-events error. Token/phase-based decoders use this rather than the generator's exact-step check.
pub(crate) fn check_progress_steps(id: &str, op: &str, steps: &[(u32, u32)]) -> Result<(), String> {
    if steps.is_empty() {
        return Err(format!(
            "progress[{id}]: {op} emitted no Progress::Step events"
        ));
    }
    let total = steps[0].1;
    if total == 0 {
        return Err(format!("progress[{id}]: Progress::Step.total was 0"));
    }
    let mut prev = 0u32;
    for &(current, t) in steps {
        if t != total {
            return Err(format!(
                "progress[{id}]: Step.total changed mid-run ({total} then {t})"
            ));
        }
        if current < 1 || current > total {
            return Err(format!(
                "progress[{id}]: Step.current {current} out of range 1..={total}"
            ));
        }
        if current <= prev {
            return Err(format!(
                "progress[{id}]: Step.current must strictly increase; saw {prev} then {current}"
            ));
        }
        prev = current;
    }
    Ok(())
}

/// Cheap-request parameters for the conformance run. Keep these at the model's *minimum* valid
/// size and a tiny step count — the suite runs `generate` several times, so the macOS-lane cost is
/// `~4 ×` one cheap render.
#[derive(Clone, Debug)]
pub struct Profile {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    /// Denoise steps the request asks for **and** the value the model is expected to resolve to:
    /// [`check_progress`] asserts `Progress::Step.total == steps`. If a model clamps/transforms
    /// `req.steps`, set this to the resolved count, not the requested one.
    pub steps: u32,
    pub seed: u64,
    /// Steps requested for [`check_cancellation`] only — needs headroom (≥ 3) so that a provider
    /// honoring cancellation visibly stops before completion. Generation is cancelled at the first
    /// step boundary, so only ~1 forward actually runs regardless of this value.
    pub cancel_steps: u32,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            prompt: "a fox".to_owned(),
            width: 256,
            height: 256,
            steps: 2,
            seed: 42,
            cancel_steps: 6,
        }
    }
}

impl Profile {
    /// The cheapest generally-valid profile: 256², 2 steps, fixed seed. 256 is a multiple of the
    /// common VAE×patch alignment (16) and ≥ every current family's `min_size`.
    pub fn cheap() -> Self {
        Self::default()
    }
}

/// The in-capability request the positive checks expect the model to accept (and the
/// progress/seed checks render from). Only the fields the profile pins are set; everything else is
/// the contract default (notably `count: 1`).
pub(super) fn base_request(profile: &Profile) -> GenerationRequest {
    GenerationRequest {
        prompt: profile.prompt.clone(),
        width: profile.width,
        height: profile.height,
        steps: Some(profile.steps),
        seed: Some(profile.seed),
        ..Default::default()
    }
}

/// The raw output pixels, flattened across images/frames — the unit the seed-determinism check
/// compares byte-for-byte. `pub(crate)` so the audio-generator harness ([`crate::audio_generator`])
/// reuses the same byte extraction for its own seed-determinism check over `GenerationOutput::Audio`.
pub(crate) fn output_bytes(out: &GenerationOutput) -> Vec<u8> {
    match out {
        GenerationOutput::Images(imgs) => {
            imgs.iter().flat_map(|i| i.pixels.iter().copied()).collect()
        }
        // RGBA (sc-24111): the same byte extraction — the interleaved buffer, alpha included, so
        // a provider whose alpha channel is seed-dependent is caught by the determinism check too.
        GenerationOutput::ImagesRgba(imgs) => {
            imgs.iter().flat_map(|i| i.pixels.iter().copied()).collect()
        }
        GenerationOutput::Video { frames, .. } => frames
            .iter()
            .flat_map(|f| f.pixels.iter().copied())
            .collect(),
        // Pure audio (sc-12834): the PCM samples' little-endian bytes are the deterministic unit.
        GenerationOutput::Audio(track) => {
            track.samples.iter().flat_map(|s| s.to_le_bytes()).collect()
        }
        GenerationOutput::Interleaved { text, images } => text
            .as_bytes()
            .iter()
            .copied()
            .chain(images.iter().flat_map(|i| i.pixels.iter().copied()))
            .collect(),
        GenerationOutput::Vector(vector) => vector
            .svg
            .as_bytes()
            .iter()
            .copied()
            .chain(vector.preview.iter().flat_map(|i| i.pixels.iter().copied()))
            .collect(),
        GenerationOutput::Latents { values, .. } => {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
    }
}

/// A `width × height` all-zero RGB image, for building conditioning the model should reject.
pub(super) fn blank_image(profile: &Profile) -> Image {
    Image {
        width: profile.width,
        height: profile.height,
        pixels: vec![0u8; profile.width as usize * profile.height as usize * 3],
    }
}

/// A `width × height` all-transparent RGBA image, for building conditioning the model should
/// reject. Fully transparent (`A = 0`) on purpose: a provider that flattens the fourth channel
/// instead of refusing the kind produces a blank white plate rather than an obvious error.
pub(super) fn blank_rgba_image(profile: &Profile) -> RgbaImage {
    RgbaImage {
        width: profile.width,
        height: profile.height,
        pixels: vec![0u8; profile.width as usize * profile.height as usize * 4],
    }
}

/// **Every** easily-constructed [`Conditioning`] whose kind the model does not advertise; empty if
/// it accepts all of the candidates (then the negative-conditioning sub-check is skipped).
///
/// Returns the whole set, not the first match. It used to `find` the first, and that made every
/// candidate after the first unreachable in practice: `Mask` leads the list and virtually no
/// provider accepts it, so a provider could advertise nothing else and still only ever be probed
/// for `Mask`. `ReferenceRgba` (sc-24111) was added to this list and was never once selected.
pub(super) fn undeclared_conditioning(caps: &Capabilities, profile: &Profile) -> Vec<Conditioning> {
    [
        Conditioning::Mask {
            image: blank_image(profile),
        },
        Conditioning::Depth {
            image: blank_image(profile),
        },
        Conditioning::Reference {
            image: blank_image(profile),
            strength: None,
        },
        // sc-24111: default-deny on transparent references, so a family that grows an RGBA
        // reference path without advertising the kind is caught here rather than by a
        // preprocessor silently flattening the fourth channel.
        Conditioning::ReferenceRgba {
            image: blank_rgba_image(profile),
            strength: None,
        },
    ]
    .into_iter()
    .filter(|c| !caps.accepts(c.kind()))
    .collect()
}

/// **Validate honesty.** Everything the descriptor advertises is accepted by `validate()`, and
/// requests that exceed the advertised surface (oversize, overcount, undeclared conditioning) are
/// rejected by `validate()` — *before* any expensive work, not by `generate()` panicking later.
pub fn check_validate_honesty(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    let desc = g.descriptor();
    let caps = &desc.capabilities;
    let id = desc.id;

    // Positive: the declared cheap request must be accepted.
    g.validate(&base_request(profile)).map_err(|e| {
        format!("validate-honesty[{id}]: the in-capability cheap request ({}x{}, {} steps) was rejected by validate(): {e}", profile.width, profile.height, profile.steps)
    })?;

    // Positive: every advertised sampler must be accepted.
    for &s in &caps.samplers {
        let mut r = base_request(profile);
        r.sampler = Some(s.into());
        if let Err(e) = g.validate(&r) {
            return Err(format!(
                "validate-honesty[{id}]: advertised sampler {s:?} was rejected by validate(): {e}"
            ));
        }
    }

    // Positive + negative: the advertised step surface must be honest — an exact menu (sc-19502) or
    // an inclusive range (sc-19559). Every ADMITTED count must validate, and a count outside must be
    // refused; the pair is the point, because each half alone is satisfiable by a broken provider: a
    // lane that ignores `req.steps` entirely (which `mlx-gen-ltx` did) passes the positive half
    // trivially, and a lane that rejects everything passes the negative half trivially.
    //
    // Skipped entirely for the unconstrained majority, so this adds no requirement to a model that
    // never opted in.
    if !caps.supported_steps.is_unconstrained() {
        // Probe the ENDPOINTS, not the whole interval: ACE-Step's range is 1..=200 and Kolors' is
        // 1..=1100, so enumerating every admitted count would run 1100 validate() calls for no
        // extra signal. An exact menu is small, so it is probed in full.
        let admitted: Vec<u32> = match &caps.supported_steps {
            StepSupport::Unconstrained => Vec::new(),
            StepSupport::Exact(counts) => counts.clone(),
            StepSupport::Range { min, max } => {
                if min == max {
                    vec![*min]
                } else {
                    vec![*min, *max]
                }
            }
        };
        for steps in admitted {
            let mut r = base_request(profile);
            r.steps = Some(steps);
            if let Err(e) = g.validate(&r) {
                return Err(format!(
                    "validate-honesty[{id}]: advertised step count {steps} was rejected by validate(): {e}"
                ));
            }
        }
        // The smallest positive count the model does NOT admit. Searching for a GAP rather than
        // always probing `ceiling + 1` keeps this meaningful for a model with a discontinuous menu
        // (a range check would admit the gap but still refuse `ceiling + 1`). The search bound is
        // `ceiling + 1`, which no constrained surface admits, so it always finds something.
        let ceiling = caps.supported_steps.ceiling().unwrap_or(0) + 1;
        if let Some(off) = (1..=ceiling).find(|s| !caps.supported_steps.admits(*s)) {
            let mut r = base_request(profile);
            r.steps = Some(off);
            if g.validate(&r).is_ok() {
                return Err(format!(
                    "validate-honesty[{id}]: step count {off} is outside the advertised surface \
                     {:?} but was accepted by validate() — an advertised step constraint that \
                     admits other counts silently ignores the caller's `steps`",
                    caps.supported_steps
                ));
            }
        }
    }

    // Negative: a size above max_size must be rejected — but only for providers whose contract
    // includes a size axis. Audio-lane providers (Modality::Audio) legitimately do NOT range-check
    // width/height: those fields are meaningless for audio, so a conformant audio model validates
    // through the size-skipping floor (Capabilities::validate_request_audio) and advertises no size
    // bound (min_size/max_size are the unused 0 — sc-13314). Probing max_size+64 (== 64x64 when
    // max_size is 0) would misfire against that exemption — the provider correctly accepts it
    // (sc-13705). The oversize check stays fully enforced for image/video providers, which always
    // advertise a real max_size; an audio provider's own surface honesty is covered by the
    // purpose-built audio_conformance suite (crate::audio_generator). This is the one entry point an
    // audio family may share with the image suite (moss-sfx, acestep), so the exemption lives here.
    if desc.modality != Modality::Audio {
        if let Some(big) = caps.max_size.checked_add(64) {
            let mut r = base_request(profile);
            r.width = big;
            r.height = big;
            if g.validate(&r).is_ok() {
                return Err(format!(
                    "validate-honesty[{id}]: a {big}x{big} request (above max_size {}) was accepted by validate()",
                    caps.max_size
                ));
            }
        }
    }

    // Negative: a count above max_count must be rejected.
    if let Some(many) = caps.max_count.checked_add(1) {
        let mut r = base_request(profile);
        r.count = many;
        if g.validate(&r).is_ok() {
            return Err(format!(
                "validate-honesty[{id}]: count {many} (above max_count {}) was accepted by validate()",
                caps.max_count
            ));
        }
    }

    // Negative: EVERY undeclared conditioning kind must be rejected — not merely the first one
    // that happens to lead the candidate list (sc-24111) — and rejected as the typed
    // `Error::Unsupported`, the variant the worker keys off to tell "refused by design" from
    // "broke" (sc-24114). A provider whose own pre-floor validation refuses a kind as `Msg`
    // reports a capability refusal as a failure.
    for cond in undeclared_conditioning(caps, profile) {
        let kind = cond.kind();
        let mut r = base_request(profile);
        r.conditioning = vec![cond];
        match g.validate(&r) {
            Ok(()) => {
                return Err(format!(
                    "validate-honesty[{id}]: undeclared {kind:?} conditioning was accepted by \
                     validate() (descriptor advertises {:?})",
                    caps.conditioning
                ));
            }
            Err(Error::Unsupported(_)) => {}
            Err(other) => {
                return Err(format!(
                    "validate-honesty[{id}]: undeclared {kind:?} conditioning was refused as \
                     {other:?} rather than Error::Unsupported — an unadvertised conditioning kind \
                     is a capability refusal, not a failure"
                ));
            }
        }
    }

    Ok(())
}

/// **Alpha-output honesty (sc-24111).** The two halves of
/// [`Capabilities::supports_alpha_output`], each of which is trivially satisfiable alone:
///
/// * a provider that does **not** advertise it must *refuse* an [`OutputChannels::Rgba`] request
///   at `validate()` — not accept it and return RGB, which is a silently wrong image (a subject
///   the caller asked to have extracted onto transparency, handed back flattened, with no channel
///   left to notice it with);
/// * a provider that **does** advertise it must accept the request *and* answer it with
///   [`GenerationOutput::ImagesRgba`] whose buffers are well-formed (`len == width · height · 4`)
///   — never `GenerationOutput::Images`.
///
/// The RGB default is checked on both: `OutputChannels::Rgb` must still yield
/// [`GenerationOutput::Images`], so advertising alpha cannot change what an untouched request
/// receives.
pub fn check_alpha_output_honesty(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    let desc = g.descriptor();
    let id = desc.id;
    if desc.modality == Modality::Audio {
        return Ok(());
    }

    // The RGB default is unaffected either way.
    let mut rgb = base_request(profile);
    rgb.output_channels = OutputChannels::Rgb;
    g.validate(&rgb).map_err(|e| {
        format!("alpha-output[{id}]: the default RGB request was rejected by validate(): {e}")
    })?;

    let mut rgba = base_request(profile);
    rgba.output_channels = OutputChannels::Rgba;

    if !desc.capabilities.supports_alpha_output {
        return match g.validate(&rgba) {
            Ok(()) => Err(format!(
                "alpha-output[{id}]: `supports_alpha_output` is false, but an \
                 `output_channels: Rgba` request was accepted by validate(). A provider that \
                 cannot emit alpha must refuse the request — returning RGB instead hands the \
                 caller a flattened image with nothing to say the alpha was dropped."
            )),
            Err(Error::Unsupported(_)) => Ok(()),
            Err(other) => Err(format!(
                "alpha-output[{id}]: an `output_channels: Rgba` request was refused, but as \
                 {other:?} rather than Error::Unsupported — an unadvertised capability is an \
                 Unsupported, which is what lets a consumer distinguish it from a bad request."
            )),
        };
    }

    // Advertised: validate must accept, and generate must answer in four channels.
    g.validate(&rgba).map_err(|e| {
        format!(
            "alpha-output[{id}]: `supports_alpha_output` is advertised, but an \
             `output_channels: Rgba` request was rejected by validate(): {e}"
        )
    })?;

    let out = g
        .generate(&rgba, &mut |_| {})
        .map_err(|e| format!("alpha-output[{id}]: the RGBA request failed to generate: {e}"))?;
    match out {
        GenerationOutput::ImagesRgba(images) => {
            if images.is_empty() {
                return Err(format!(
                    "alpha-output[{id}]: the RGBA request returned zero images"
                ));
            }
            for (i, image) in images.iter().enumerate() {
                image
                    .validate()
                    .map_err(|e| format!("alpha-output[{id}]: RGBA image {i} is malformed: {e}"))?;
                if image.channels() != 4 {
                    return Err(format!(
                        "alpha-output[{id}]: RGBA image {i} reports {} channels, not 4",
                        image.channels()
                    ));
                }
            }
        }
        other => {
            return Err(format!(
                "alpha-output[{id}]: an `output_channels: Rgba` request returned {} instead of \
                 GenerationOutput::ImagesRgba — an alpha-capable provider must answer in four \
                 channels, not silently composite.",
                output_variant_name(&other)
            ));
        }
    }

    // ...and the RGB default is still three channels on the very same provider.
    match g.generate(&rgb, &mut |_| {}) {
        Ok(GenerationOutput::Images(_)) => Ok(()),
        Ok(other) => Err(format!(
            "alpha-output[{id}]: the default `output_channels: Rgb` request returned {} instead \
             of GenerationOutput::Images — advertising alpha must not change what an untouched \
             request receives.",
            output_variant_name(&other)
        )),
        Err(e) => Err(format!(
            "alpha-output[{id}]: the default RGB request failed to generate: {e}"
        )),
    }
}

/// The variant name of a [`GenerationOutput`], for conformance failure messages.
pub(super) fn output_variant_name(out: &GenerationOutput) -> &'static str {
    match out {
        GenerationOutput::Images(_) => "GenerationOutput::Images",
        GenerationOutput::ImagesRgba(_) => "GenerationOutput::ImagesRgba",
        GenerationOutput::Video { .. } => "GenerationOutput::Video",
        GenerationOutput::Audio(_) => "GenerationOutput::Audio",
        GenerationOutput::Interleaved { .. } => "GenerationOutput::Interleaved",
        GenerationOutput::Vector(_) => "GenerationOutput::Vector",
        GenerationOutput::Latents { .. } => "GenerationOutput::Latents",
    }
}

/// **Progress.** `Progress::Step{current,total}` is monotone and complete: `current` runs exactly
/// `1..=total`, `total` is constant, and `total` equals the profile's resolved step count.
pub fn check_progress(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    check_progress_with(g, &base_request(profile), Some(profile.steps))
}

/// **Progress (request-supplied).** The general form of [`check_progress`] for providers whose
/// `generate` needs a request the text-only `base_request` cannot express — image→video (Wan I2V),
/// super-resolution (SeedVR2), and the renderer families (scail2), the same shape as
/// [`check_cancellation_with`]. Asserts `Progress::Step{current,total}` is monotone and complete
/// (`current` runs exactly `1..=total`, `total` constant); when `expected_total` is `Some`, `total`
/// must equal it (pass the value the model resolves the request's step count to — for a multi-stage
/// pipeline that folds its stages into one bar, the folded grand total).
pub fn check_progress_with(
    g: &dyn Generator,
    req: &GenerationRequest,
    expected_total: Option<u32>,
) -> Result<(), String> {
    let id = g.descriptor().id;
    let mut steps: Vec<(u32, u32)> = Vec::new();
    g.generate(req, &mut |p| {
        if let Progress::Step { current, total } = p {
            steps.push((current, total));
        }
    })
    .map_err(|e| format!("progress[{id}]: generate() failed on the cheap request: {e}"))?;

    if steps.is_empty() {
        return Err(format!(
            "progress[{id}]: generate() emitted no Progress::Step events"
        ));
    }
    let total = steps[0].1;
    if let Some((c, t)) = steps.iter().find(|(_, t)| *t != total) {
        return Err(format!(
            "progress[{id}]: Step.total changed mid-run ({total} then {t} at current={c})"
        ));
    }
    let observed: Vec<u32> = steps.iter().map(|(c, _)| *c).collect();
    let expected: Vec<u32> = (1..=total).collect();
    if observed != expected {
        return Err(format!(
            "progress[{id}]: Step.current must be exactly 1..={total} (monotone, complete, no repeats); got {observed:?}"
        ));
    }
    if let Some(want) = expected_total {
        if total != want {
            return Err(format!(
                "progress[{id}]: Step.total ({total}) != the expected resolved step count ({want}). \
                 Pass the value the model resolves the request's steps to.",
            ));
        }
    }
    Ok(())
}

/// **Progress contract (the whole-class property, sc-11133 / F-030/F-050/F-136/F-162/F-164).** The
/// structural invariant every `generate` must satisfy, checked over the *ordered* event stream rather
/// than just the `Step` values [`check_progress`] inspects:
///
/// 1. **Monotone, in-bounds `Step`.** `Step.current` is non-decreasing and never exceeds `Step.total`
///    (no >100% overrun — the F-050 multi-eval-sampler class), and `Step.total` is constant.
/// 2. **Reaches `total`.** The final `Step.current` equals `Step.total` — the bar is never frozen
///    below completion (the F-030 PiD-early-stop class where a truncated schedule never reaches its
///    advertised total).
/// 3. **`Decoding` exactly once.** The `Progress::Decoding` phase is emitted once — not zero
///    times (frozen through the longest stage — F-030) and not once-per-output (the restarting-bar
///    class — F-136/F-162). Optional `PostProcessing` may follow without another step or decode.
///
/// This is deliberately *laxer than* [`check_progress`] on the `Step` axis (non-decreasing with
/// repeats allowed, rather than exactly `1..=total`) so it fits multi-stage / folded-bar pipelines,
/// while adding the `Decoding`-cardinality guarantee [`check_progress`] does not express. Providers
/// that fold N outputs into one bar (`total = N × steps`) satisfy it; providers that restart the bar
/// per output, overrun it, or skip `Decoding` fail it. Use [`check_progress_contract_with`] for the
/// image→video / super-resolution / renderer families whose `generate` needs a request the text-only
/// `base_request` cannot express.
pub fn check_progress_contract(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    check_progress_contract_with(g, &base_request(profile))
}

/// **Progress contract (request-supplied).** The general form of [`check_progress_contract`] for
/// providers whose `generate` needs conditioning the text-only `base_request` cannot supply
/// (image→video, super-resolution, the renderer families) — the same shape as
/// [`check_cancellation_with`]. Asserts the same three invariants: monotone in-bounds `Step`, the bar
/// reaches `total`, and `Progress::Decoding` is emitted exactly once.
pub fn check_progress_contract_with(
    g: &dyn Generator,
    req: &GenerationRequest,
) -> Result<(), String> {
    let id = g.descriptor().id;
    let mut events = Vec::new();
    g.generate(req, &mut |event| events.push(event))
        .map_err(|e| {
            format!("progress-contract[{id}]: generate() failed on the cheap request: {e}")
        })?;
    check_progress_events(id, &events)
}

/// Check the same progress contract on a recorded native generation. Existing output or
/// performance proofs can share this assertion without rendering a second time.
pub fn check_progress_events(id: &str, events: &[Progress]) -> Result<(), String> {
    let mut steps: Vec<(u32, u32)> = Vec::new();
    let mut decoding_count = 0u32;
    for &p in events {
        match p {
            Progress::Step { current, total } => steps.push((current, total)),
            Progress::Decoding => decoding_count += 1,
            Progress::PromptUpsamplingComplete
            | Progress::PromptEncodingComplete
            | Progress::PostProcessing
            | Progress::ConditioningComplete
            | Progress::Loading(_)
            | Progress::Upsampling { .. } => {}
        }
    }

    if steps.is_empty() {
        return Err(format!(
            "progress-contract[{id}]: generate() emitted no Progress::Step events"
        ));
    }
    let total = steps[0].1;
    if total == 0 {
        return Err(format!(
            "progress-contract[{id}]: Progress::Step.total was 0"
        ));
    }
    let mut prev = 0u32;
    for &(current, t) in &steps {
        if t != total {
            return Err(format!(
                "progress-contract[{id}]: Step.total changed mid-run ({total} then {t} at current={current})"
            ));
        }
        if current > total {
            return Err(format!(
                "progress-contract[{id}]: Step.current {current} exceeds total {total} (>100% overrun — \
                 a multi-eval sampler or wrapped counter must clamp/derive current so it never overruns; F-050)"
            ));
        }
        if current < prev {
            return Err(format!(
                "progress-contract[{id}]: Step.current must be monotone non-decreasing; saw {prev} then {current}"
            ));
        }
        prev = current;
    }
    if prev != total {
        return Err(format!(
            "progress-contract[{id}]: Step.current reached {prev} but total is {total} — the bar must reach \
             its total by completion (a truncated/early-stopped schedule must report the effective total, not \
             a stale one; F-030)"
        ));
    }
    if decoding_count != 1 {
        return Err(format!(
            "progress-contract[{id}]: Progress::Decoding was emitted {decoding_count} times, expected exactly 1 \
             (zero = the decode stage is invisible/frozen; >1 = the bar restarts per output — F-030/F-136/F-162)"
        ));
    }
    Ok(())
}

/// **Cancellation.** Tripping `CancelFlag` at the first step boundary makes `generate` return the
/// **typed** `Err(Error::Canceled)` (not a stringified `Msg`) within a bounded number of further
/// steps (≤ 2), and produces no partial output.
pub fn check_cancellation(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    let mut req = base_request(profile);
    // `cancel_steps` is headroom, not a knob every model has (sc-19502). A model advertising a fixed
    // schedule (`Capabilities::supported_steps`) refuses any other count, so handing it the profile's
    // headroom value would fail `validate` and report a CANCELLATION defect for a step-count
    // rejection. Fall back to the largest advertised count — it is the most headroom the model can
    // legally be given, and for the distilled LTX schedule that is 8, well past the ≥ 3 this needs.
    let caps = &g.descriptor().capabilities;
    req.steps = Some(if caps.supported_steps.admits(profile.cancel_steps) {
        profile.cancel_steps
    } else {
        // The most headroom the model can legally be given. For the distilled LTX schedule that is
        // 8, well past the ≥ 3 this needs; for a ranged model the profile value is admitted, so
        // this arm is only reached by an exact menu.
        caps.supported_steps
            .ceiling()
            .unwrap_or(profile.cancel_steps)
    });
    check_cancellation_with(g, &req)
}

/// **Cancellation (request-supplied).** The general form of [`check_cancellation`] for providers
/// whose `generate` needs conditioning the text-only `base_request` cannot supply — image→video
/// (Wan I2V), super-resolution (SeedVR2), and the renderer families (scail2). The caller builds
/// a model-appropriate request (its own conditioning + a step count with headroom, ≥ 3, so a
/// honoring provider visibly stops before completion); this helper trips `req.cancel` at the first
/// emitted `Progress::Step` and asserts `generate` returns the **typed** `Err(Error::Canceled)`
/// within a bounded number of further steps (≤ 2), with no partial output.
pub fn check_cancellation_with(g: &dyn Generator, req: &GenerationRequest) -> Result<(), String> {
    let id = g.descriptor().id;
    let cancel = req.cancel.clone();

    let mut tripped = false;
    let mut steps_after_trip = 0u32;
    let mut last_current = 0u32;
    let result = g.generate(req, &mut |p| {
        if let Progress::Step { current, .. } = p {
            last_current = current;
            if tripped {
                steps_after_trip += 1;
            } else {
                cancel.cancel();
                tripped = true;
            }
        }
    });

    if !tripped {
        return Err(format!(
            "cancellation[{id}]: no Progress::Step was emitted, so cancellation could not be exercised \
             (a provider must report step progress for cooperative cancellation to be observable)"
        ));
    }
    match result {
        Ok(_) => Err(format!(
            "cancellation[{id}]: generate() ran to completion despite CancelFlag set at step 1 \
             (reached step {last_current}); it must return Err(Error::Canceled)"
        )),
        Err(Error::Canceled) if steps_after_trip > 2 => Err(format!(
            "cancellation[{id}]: returned Canceled but emitted {steps_after_trip} further Progress::Step events \
             after the cancel trip (contract allows at most 2)"
        )),
        Err(Error::Canceled) => Ok(()),
        Err(other) => Err(format!(
            "cancellation[{id}]: must return the typed Err(Error::Canceled) on cancel, got {other:?} \
             — a stringified Error::Msg breaks the typed-cancellation contract (epic 3720 D3)"
        )),
    }
}

/// **Pre-generate cancellation (the non-denoise-seam class).** A request whose `CancelFlag` is
/// **already tripped when `generate` is called** must return the typed `Err(Error::Canceled)` and
/// produce no output — the provider must consult the flag *before* running its expensive pre-denoise
/// work (prompt/vision encode, reference VAE encodes, identity tower, sequential component loads),
/// not only inside the denoise loop.
///
/// This complements [`check_cancellation`], which trips the flag *mid-denoise* (at the first emitted
/// `Progress::Step`) and therefore only exercises the denoise loop. The whole class of "cancellation
/// regresses at the encode / VAE-decode / identity / load seams the denoise loop doesn't cover"
/// (the sc-11128 / F-018/F-019/F-029/F-037/F-108/F-142/F-135 family) is what this check mechanically
/// guards: a provider that runs its full encode→denoise→decode before ever looking at the flag fails
/// here even though it might pass the mid-denoise check. Mirrors the captioner's pre-inference
/// cancellation contract ([`check_captioner_cancellation`]).
///
/// Note on lazy backends: because this hands an *already*-cancelled request, the provider's up-front
/// check observes the trip without needing a forced `eval` — the false-green trap (a cancel arriving
/// *during* a lazily-built encode) is a per-provider concern the provider's own tests must cover by
/// forcing materialization at the seam; the contract-level guarantee this enforces is that such a
/// check exists at all.
pub fn check_precancellation(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    check_precancellation_with(g, &base_request(profile))
}

/// **Pre-generate cancellation (request-supplied).** The general form of [`check_precancellation`]
/// for providers whose `generate` needs conditioning the text-only `base_request` cannot supply
/// (image→video, super-resolution, the renderer families) — the same shape as
/// [`check_cancellation_with`]. Trips `req.cancel` up front, then asserts the typed
/// `Err(Error::Canceled)` with no partial output.
pub fn check_precancellation_with(
    g: &dyn Generator,
    req: &GenerationRequest,
) -> Result<(), String> {
    let id = g.descriptor().id;
    let mut req = req.clone();
    req.cancel = Default::default();
    req.cancel.cancel();
    match g.generate(&req, &mut |_| {}) {
        Ok(_) => Err(format!(
            "pre-cancellation[{id}]: generate() returned Ok despite a CancelFlag already tripped at \
             call time; it must consult req.cancel before its pre-denoise encode/load work and return \
             Err(Error::Canceled)"
        )),
        Err(Error::Canceled) => Ok(()),
        Err(other) => Err(format!(
            "pre-cancellation[{id}]: must return the typed Err(Error::Canceled) for an already-cancelled \
             request, got {other:?} — a provider that only checks cancel inside the denoise loop (or \
             stringifies the error) fails the non-denoise-seam contract (sc-11128)"
        )),
    }
}

/// **Seed determinism (same backend).** Two runs of the identical request+seed produce
/// byte-identical output. Cross-backend equality is *not* a goal (RNG algorithms differ); this is
/// the guarantee that makes the seeded per-step RNG (D6) mandatory.
pub fn check_seed_determinism(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    let id = g.descriptor().id;
    let req = base_request(profile);
    let a = g
        .generate(&req, &mut |_| {})
        .map_err(|e| format!("seed[{id}]: first generate() failed: {e}"))?;
    let b = g
        .generate(&req, &mut |_| {})
        .map_err(|e| format!("seed[{id}]: second generate() failed: {e}"))?;
    let (ba, bb) = (output_bytes(&a), output_bytes(&b));
    if ba.len() != bb.len() {
        return Err(format!(
            "seed[{id}]: same seed produced different output sizes ({} vs {} bytes)",
            ba.len(),
            bb.len()
        ));
    }
    if let Some(i) = ba.iter().zip(&bb).position(|(x, y)| x != y) {
        return Err(format!(
            "seed[{id}]: same request+seed produced different pixels (first diff at byte {i}: {} vs {}, of {} bytes)",
            ba[i], bb[i], ba.len()
        ));
    }
    // A provider that *ignores* the seed would also pass the identical-twice check above, so verify a
    // DIFFERENT seed actually changes the output (F-085).
    let mut req_alt = base_request(profile);
    req_alt.seed = Some(profile.seed.wrapping_add(0x9E37_79B9));
    let c = g
        .generate(&req_alt, &mut |_| {})
        .map_err(|e| format!("seed[{id}]: alternate-seed generate() failed: {e}"))?;
    let bc = output_bytes(&c);
    if bc.len() == ba.len() && bc.iter().zip(&ba).all(|(x, y)| x == y) {
        return Err(format!(
            "seed[{id}]: a different seed produced byte-identical output ({} bytes) — the provider \
             appears to ignore the seed",
            ba.len()
        ));
    }
    Ok(())
}

/// **CFG-off render (sc-17418).** For a model that advertises `supports_guidance`, `guidance = 1.0`
/// — classifier-free guidance **off**, a single conditioned branch — must be either honestly
/// rejected by `validate` or actually served by `generate`. What it must never be is *accepted and
/// then fatal*, which is what sc-14195 was: candle SDXL passed `guidance = 1.0` through `validate`
/// and then died mid-denoise on `shape mismatch in matmul, lhs: [10, 4096, 64], rhs: [20, 64, 77]`,
/// because the conditioning stayed CFG-batched while the latent did not.
///
/// [`Profile`] never sets `guidance`, so before this check **no family on either backend had ever
/// run a CFG-off render under conformance** — which is precisely why sc-14195 stayed green in CI
/// for the whole time the lane was broken. The CFG on/off fork is hand-written per family, so this
/// is a regression guard against the next family repeating it, not a claim about today's tree.
///
/// Two things are asserted, and the second is the one with teeth:
///
/// 1. **Accepted ⇒ renders.** If `validate` takes it, `generate` must not fail. A model that cannot
///    serve CFG-off is expected to say so in `validate` (the honest-rejection stance the shared
///    validate-honesty check already rewards); an `Err` from `validate` skips the rest.
/// 2. **The negative prompt is inert at exactly 1.0.** Two renders that differ *only* in their
///    negative prompt must be byte-identical. This is not a stylistic claim — at `g = 1.0` the CFG
///    combine `uncond + g·(cond − uncond)` reduces algebraically to `cond`, so the unconditional
///    branch cannot influence the result under *any* correct implementation, whether the engine
///    folds to a single forward or literally runs the combine. An engine that narrowed its
///    conditioning to the **wrong row** would render the negative prompt instead of the prompt, and
///    would fail here — which a "does it still error?" check cannot catch, since narrowing to the
///    wrong row stops erroring just as well as narrowing to the right one.
///
/// Costs at most two `generate` calls, and none at all for a CFG-free model.
pub fn check_cfg_off_render(g: &dyn Generator, profile: &Profile) -> Result<(), String> {
    let d = g.descriptor();
    let id = d.id;
    // CFG-free families (distilled/guidance-embedded: chroma, krea, ltx, seedvr2, the turbo tiers)
    // advertise no guidance axis, so there is no CFG-off contract to hold them to.
    if !d.capabilities.supports_guidance {
        return Ok(());
    }
    let has_negative = d.capabilities.supports_negative_prompt;
    let cfg_off = |negative: Option<&str>| {
        let mut req = base_request(profile);
        req.guidance = Some(1.0);
        req.negative_prompt = negative.map(str::to_owned);
        req
    };

    // Probe with the first negative prompt when the model takes one, so the two-render comparison
    // below reuses this render rather than paying for a third.
    let first = cfg_off(has_negative.then_some(CFG_OFF_NEGATIVE_A));
    // An honest rejection is a legitimate stance; only silent acceptance obliges a working render.
    if g.validate(&first).is_err() {
        return Ok(());
    }
    let out_a = g.generate(&first, &mut |_| {}).map_err(|e| {
        format!(
            "cfg_off[{id}]: validate() accepted guidance = 1.0 but generate() failed: {e} — a model \
             that cannot serve the CFG-off single-branch path must reject it in validate() with an \
             actionable error, not fail mid-denoise (sc-14195). If this is a batch/shape error, the \
             conditioning is still CFG-batched while the latent is not."
        )
    })?;

    if !has_negative {
        return Ok(());
    }
    let second = cfg_off(Some(CFG_OFF_NEGATIVE_B));
    if g.validate(&second).is_err() {
        return Ok(());
    }
    let out_b = g.generate(&second, &mut |_| {}).map_err(|e| {
        format!("cfg_off[{id}]: generate() with a second negative prompt failed: {e}")
    })?;

    let (ba, bb) = (output_bytes(&out_a), output_bytes(&out_b));
    if ba.len() != bb.len() {
        return Err(format!(
            "cfg_off[{id}]: changing only the negative prompt at guidance = 1.0 changed the output \
             SIZE ({} vs {} bytes) — at CFG-off the negative branch must not be consumed at all",
            ba.len(),
            bb.len()
        ));
    }
    if let Some(i) = ba.iter().zip(&bb).position(|(x, y)| x != y) {
        return Err(format!(
            "cfg_off[{id}]: at guidance = 1.0 the negative prompt changed the output (first diff at \
             byte {i}: {} vs {}, of {} bytes). At g = 1.0 the CFG combine reduces to the conditional \
             prediction, so the unconditional/negative branch must be inert. The usual cause is a \
             CFG-off path that narrows its conditioning to the WRONG row — rendering the negative \
             prompt instead of the prompt (sc-14195).",
            ba[i],
            bb[i],
            ba.len()
        ));
    }
    Ok(())
}

/// The two negative prompts [`check_cfg_off_render`] swaps between. Deliberately describing very
/// different images, so an engine that wrongly consumes the negative branch produces a visibly
/// different render rather than two near-identical ones that might collide byte-for-byte.
pub(super) const CFG_OFF_NEGATIVE_A: &str = "a red circle on a plain white background";
pub(super) const CFG_OFF_NEGATIVE_B: &str = "a dense city street at night, neon signs, heavy rain";

/// **Named-component load gate (sc-13658).** A model that declares
/// [`required_components`](gen_core::ModelDescriptor::required_components) must convert a missing or
/// unrecognized [`LoadSpec::components`](gen_core::LoadSpec::components) entry into a **load-time**
/// error — not a mid-render fetch (the perth class this seam exists to kill) and not a first-`generate`
/// failure. Given the provider's fallible `load` closure, a `base_spec` that stages every required
/// component (so `load` clears the gate), and the model's declared `required` ids, this asserts:
///
/// 1. **Missing required component → load error.** Removing any one required id from
///    `base_spec.components` makes `load` return `Err`, and the error names the missing id (so the
///    failure is provably the component gate — [`gen_core::require_component`] — not an unrelated
///    load error).
/// 2. **Unknown component key → load error.** Adding a component key the model does not declare makes
///    `load` return `Err` (the [`gen_core::reject_unknown_components`] typed-`Unsupported` guard).
///
/// It drives the provider's real `load`, so it exercises the actual validators rather than a mock —
/// a provider that forgets to call `require_component` (silently proceeding to a mid-render fetch) or
/// `reject_unknown_components` (silently ignoring a stray key) fails here. Only meaningful for a model
/// with a non-empty `required_components`; returns `Ok(())` when the gate holds.
pub fn check_component_load_gate(
    load: impl Fn(&gen_core::LoadSpec) -> gen_core::Result<Box<dyn Generator>>,
    base_spec: &gen_core::LoadSpec,
    required: &[&str],
) -> Result<(), String> {
    if required.is_empty() {
        return Err(
            "component-load-gate: `required` is empty — this check only applies to a model that \
             declares required_components"
                .to_string(),
        );
    }

    // 1. Each required component, removed in turn, must make load() fail — and fail *because of* that
    //    component (its id must appear in the error), not for some unrelated reason.
    for &missing in required {
        let mut spec = base_spec.clone();
        spec.components.remove(missing);
        match load(&spec) {
            Ok(_) => {
                return Err(format!(
                    "component-load-gate: load() succeeded with the required component '{missing}' \
                     missing — a declared required component must be a load-time error (call \
                     gen_core::require_component in load(), before any weight read or generate)"
                ));
            }
            Err(e) => {
                let msg = e.to_string();
                if !msg.contains(missing) {
                    return Err(format!(
                        "component-load-gate: load() failed with '{missing}' missing, but the error \
                         did not name the component ({msg:?}) — the failure must be the missing \
                         component gate, not an unrelated load error"
                    ));
                }
            }
        }
    }

    // 2. A component key the model does not declare must be rejected at load.
    let bogus = "__testkit_unknown_component__";
    let mut spec = base_spec.clone();
    spec.components.insert(
        bogus.to_owned(),
        gen_core::WeightsSource::File(std::path::PathBuf::from("/dev/null")),
    );
    match load(&spec) {
        Ok(_) => Err(format!(
            "component-load-gate: load() accepted an unrecognized component key '{bogus}' — an \
             unknown component key must be rejected at load (call \
             gen_core::reject_unknown_components in load())"
        )),
        Err(_) => Ok(()),
    }
}

/// Run the full conformance suite against a freshly-`make`d generator. Panics with every failure
/// aggregated (one bullet per failed guarantee) — the test-helper idiom, like a fat `assert`.
///
/// `make` is `Fn` so callers may hand it an explicit registry loader
/// (`|| registry.load(id, &spec).unwrap()`) or an in-crate stub; it is invoked once. The generator is shared across checks (`generate` is
/// `&self` and stateless across calls), so the whole suite is one model load.
pub fn conformance(make: impl Fn() -> Box<dyn Generator>, profile: &Profile) {
    let g = make();
    let g: &dyn Generator = g.as_ref();

    type Check = fn(&dyn Generator, &Profile) -> Result<(), String>;
    let checks: [Check; 8] = [
        check_validate_honesty,
        check_progress,
        check_progress_contract,
        check_cancellation,
        check_precancellation,
        check_seed_determinism,
        check_cfg_off_render,
        // sc-24111. In the SHARED array, not hand-called by the two providers that advertise
        // alpha: the half that matters most is the NEGATIVE one — every provider that does not
        // advertise `supports_alpha_output` must refuse an `OutputChannels::Rgba` request rather
        // than silently return RGB — and only a provider that never runs this check can regress
        // it. It is inert for an audio-modality descriptor and costs a non-advertising provider
        // one extra `validate()` call.
        check_alpha_output_honesty,
    ];

    let failures: Vec<String> = checks
        .into_iter()
        .filter_map(|f| f(g, profile).err())
        .collect();
    crate::panic_on_failures(
        "gen-core conformance",
        g.descriptor().id,
        Some(g.descriptor().backend),
        &failures,
    );
}
