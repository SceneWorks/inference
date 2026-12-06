//! The YuE engine: one call runs tokenizer → (ICL encoder) → stage 1 → stage 2 → xcodec → Vocos →
//! low-band splice through the [`StageSet`] seams and returns the mix plus the vocal and
//! instrumental stems.
//!
//! ## Staged residency
//!
//! Each stage is loaded when its turn comes and **released before the next stage loads**, so the
//! resident floor is the largest single stage, not the sum: the 7B stage-1 LM is dropped before the
//! stage-2 LM loads, and both are gone before the codec and the vocoders load. The ICL encoder
//! (xcodec encoder + HuBERT) is released before stage 1 loads.
//!
//! The decode stage's working set does not grow with song length: the production codec decoder
//! and Vocos upsampler evaluate [`DECODE_CHUNK_FRAMES`](crate::codec::DECODE_CHUNK_FRAMES) frames
//! at a time with exact seams (see [`crate::codec`] / [`crate::vocoder`]); only the song-length
//! f32 stems and codec embeddings are held whole. The low-band splice runs over the whole song, so
//! its global low-band RMS match and the limiter's global peak are unchanged by the chunking.
//!
//! ## Progress and cancellation
//!
//! The engine owns the stage-1 decode loop and checks the render's [`CancelFlag`] before every
//! [`Stage1Model::step`](crate::stage1::Stage1Model::step), so a cancel during stage 1 returns
//! [`gen_core::Error::Canceled`] within one decode step whatever the stage-1 implementation. The
//! flag is also checked before every stage load and handed to every later stage. Progress is
//! reported per lyric segment ([`YueEvent`]).

use candle_audio::cuda_graph::CudaGraphPolicy;
use candle_audio::gen_core::{self, CancelFlag};

use crate::config::{Assets, Tier, Variant, YueRequest};
use crate::splice::{SplicedMix, TrackPair};
use crate::stage1::{LayerResidency, SegmentStart, Stage1Step};
use crate::stages::{Stage1PolicyLoader, Stage1ResidencyLoader, Stage2PolicyLoader, StageSet};
use crate::tokenizer::PromptInput;
use crate::tokens::{split_raw_output, TrackCodes, CODEBOOK_SIZE, EOA};
use crate::vocoder::Track;

/// A pipeline stage, as named in [`YueEvent`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Prompt builder.
    Tokenizer,
    /// ICL reference encoder.
    IclEncoder,
    /// Stage-1 LM.
    Stage1,
    /// Stage-2 LM.
    Stage2,
    /// xcodec decoder.
    Codec,
    /// Vocos upsamplers.
    Vocoder,
}

/// What the engine reports while it renders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum YueEvent {
    /// A segment prompt is being prefilled.
    PromptEncodingStarted,
    /// The segment prefill yielded before token sampling.
    PromptEncodingComplete,
    /// A stage's weights were loaded.
    StageLoaded(Stage),
    /// A stage's weights were released.
    StageReleased(Stage),
    /// Stage 1 started lyric segment `index` of `total`.
    SegmentStarted {
        /// 0-based segment index.
        index: usize,
        /// Segments this render runs.
        total: usize,
        /// The section label (`verse`, `chorus`, …).
        label: String,
    },
    /// Stage 1 finished lyric segment `index` of `total`.
    SegmentFinished {
        /// 0-based segment index.
        index: usize,
        /// Segments this render runs.
        total: usize,
        /// Tokens the segment produced.
        tokens: usize,
    },
    /// Stage 2 finished upsampling one track.
    TrackUpsampled(Track),
    /// The codec + vocoder decode began.
    Decoding,
}

/// A finished render: mono audio at [`sample_rate`](Self::sample_rate), all three the same length.
#[derive(Clone, Debug, PartialEq)]
pub struct YueOutput {
    /// The final mix (after the low-band splice).
    pub mix: Vec<f32>,
    /// The vocal stem.
    pub vocals: Vec<f32>,
    /// The instrumental stem.
    pub instrumental: Vec<f32>,
    /// Output sample rate ([`crate::vocoder::SAMPLE_RATE`]).
    pub sample_rate: u32,
}

/// One loaded (lazy) YuE engine: a variant, its staged assets, the asserted tier, and its stages.
#[derive(Clone)]
pub struct YueEngine {
    variant: Variant,
    assets: Assets,
    tier: Option<Tier>,
    stages: StageSet,
    stage1_residency: LayerResidency,
    cuda_graphs: CudaGraphPolicy,
    stage1_residency_loader: Option<Stage1ResidencyLoader>,
    stage1_policy_loader: Option<Stage1PolicyLoader>,
    stage2_policy_loader: Option<Stage2PolicyLoader>,
}

impl std::fmt::Debug for YueEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YueEngine")
            .field("variant", &self.variant)
            .field("assets", &self.assets)
            .field("tier", &self.tier)
            .field("stages", &self.stages)
            .field("stage1_residency", &self.stage1_residency)
            .field("cuda_graphs", &self.cuda_graphs)
            .finish_non_exhaustive()
    }
}

/// Emit `StageReleased` when a stage handle goes out of scope, after the stage itself drops.
fn release<T: ?Sized>(stage: Stage, handle: Box<T>, on_event: &mut dyn FnMut(YueEvent)) {
    drop(handle);
    on_event(YueEvent::StageReleased(stage));
}

fn check_cancel(cancel: &CancelFlag) -> gen_core::Result<()> {
    if cancel.is_cancelled() {
        Err(gen_core::Error::Canceled)
    } else {
        Ok(())
    }
}

impl YueEngine {
    /// Construct an engine. Nothing is loaded until [`render`](Self::render).
    pub fn new(variant: Variant, assets: Assets, tier: Option<Tier>, stages: StageSet) -> Self {
        Self {
            variant,
            assets,
            tier,
            stages,
            stage1_residency: LayerResidency::Resident,
            cuda_graphs: CudaGraphPolicy::Auto,
            stage1_residency_loader: None,
            stage1_policy_loader: None,
            stage2_policy_loader: None,
        }
    }

    /// Configure the default stage-1 [`LayerResidency`] used by [`Self::render`] (`OPT-20`).
    pub fn with_stage1_residency(mut self, residency: LayerResidency) -> Self {
        self.stage1_residency = residency;
        if residency.is_host_streamed() {
            self.cuda_graphs = CudaGraphPolicy::Disabled;
        }
        self
    }

    /// Configure the E11 droppable-rung [`CudaGraphPolicy`] for Stage 1 and Stage 2 AR decode
    /// (`OPT-19`, `SW-7446`). Host-streamed stage-1 renders always force
    /// [`CudaGraphPolicy::Disabled`].
    pub fn with_cuda_graphs(mut self, policy: CudaGraphPolicy) -> Self {
        self.cuda_graphs = policy;
        self
    }

    /// Install a residency-aware stage-1 loader used when per-request or engine-level
    /// [`LayerResidency`] selects layer streaming (`OPT-20`).
    pub fn with_stage1_residency_loader(mut self, loader: Stage1ResidencyLoader) -> Self {
        self.stage1_residency_loader = Some(loader);
        self
    }

    /// Install a residency- and CUDA-graph-policy-aware stage-1 loader (`OPT-19` × `OPT-20`).
    pub fn with_stage1_policy_loader(mut self, loader: Stage1PolicyLoader) -> Self {
        self.stage1_policy_loader = Some(loader);
        self
    }

    /// Install a CUDA-graph-policy-aware stage-2 loader (`OPT-19`).
    pub fn with_stage2_policy_loader(mut self, loader: Stage2PolicyLoader) -> Self {
        self.stage2_policy_loader = Some(loader);
        self
    }

    /// The engine's default stage-1 layer residency policy.
    pub fn stage1_residency(&self) -> LayerResidency {
        self.stage1_residency
    }

    /// The engine's configured E11 droppable-rung CUDA-graph policy (`OPT-19`).
    pub fn cuda_graphs(&self) -> CudaGraphPolicy {
        self.cuda_graphs
    }

    /// Effective E11 droppable-rung CUDA-graph policy for one render with `stage1_residency`:
    /// host-streamed renders (`OPT-20` optimized composition) always disable CUDA graphs so zero
    /// graph workspace or param-cache bytes are reserved.
    pub fn effective_cuda_graphs(&self, stage1_residency: LayerResidency) -> CudaGraphPolicy {
        if stage1_residency.is_host_streamed() {
            CudaGraphPolicy::Disabled
        } else {
            self.cuda_graphs
        }
    }

    /// The stage-1 variant.
    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// The asserted LM tier (`None` = detect from the staged snapshots).
    pub fn tier(&self) -> Option<Tier> {
        self.tier
    }

    /// The staged assets.
    pub fn assets(&self) -> &Assets {
        &self.assets
    }

    /// Render one song.
    pub fn render(
        &self,
        req: &YueRequest,
        cancel: &CancelFlag,
        on_event: &mut dyn FnMut(YueEvent),
    ) -> gen_core::Result<YueOutput> {
        self.render_with_stage1_residency(req, self.stage1_residency, cancel, on_event)
    }

    /// Render one song with an explicit per-request stage-1 [`LayerResidency`] override (`OPT-20`).
    pub fn render_with_stage1_residency(
        &self,
        req: &YueRequest,
        stage1_residency: LayerResidency,
        cancel: &CancelFlag,
        on_event: &mut dyn FnMut(YueEvent),
    ) -> gen_core::Result<YueOutput> {
        let id = self.variant.id();
        req.validate(self.variant)?;
        check_cancel(cancel)?;
        let s = &self.stages;

        // ICL reference → codec token block (encoder released before anything else loads).
        let icl_codes = match &req.icl {
            Some(reference) => {
                let encoder = (s.icl_encoder)(&self.assets)?;
                on_event(YueEvent::StageLoaded(Stage::IclEncoder));
                let codes = encoder.encode(reference, cancel);
                release(Stage::IclEncoder, encoder, on_event);
                Some(codes?)
            }
            None => None,
        };

        // Prompt.
        check_cancel(cancel)?;
        let tokenizer = (s.tokenizer)(&self.assets)?;
        on_event(YueEvent::StageLoaded(Stage::Tokenizer));
        let prompt = tokenizer.build(&PromptInput {
            genres: &req.genres,
            lyrics: &req.lyrics,
            icl: icl_codes.as_ref(),
        });
        release(Stage::Tokenizer, tokenizer, on_event);
        let prompt = prompt?;
        if prompt.segments.is_empty() {
            return Err(gen_core::Error::Msg(format!(
                "{id}: the lyrics produced no segments"
            )));
        }
        let total = prompt.segments.len().min(req.segments as usize);

        // Stage 1: segment-by-segment codebook-0 decode, cancel checked before every step.
        // Thread the unified CancelFlag into stage-1 `candle-llm` weight loading via the shared
        // load-cancel guard so mid-load cancels abort promptly too.
        let effective_cuda_graphs = self.effective_cuda_graphs(stage1_residency);
        check_cancel(cancel)?;
        let mut stage1 = {
            let _graph_scope = effective_cuda_graphs
                .is_disabled()
                .then(|| candle_llm::decode::cuda_graphs_scope(Some(false)));
            let _load_cancel = candle_llm::core_llm::install_load_cancel(Some(cancel.clone()));
            if let Some(loader) = &self.stage1_policy_loader {
                (loader)(
                    &self.assets,
                    self.tier,
                    stage1_residency,
                    effective_cuda_graphs,
                )?
            } else if let Some(loader) = &self.stage1_residency_loader {
                (loader)(&self.assets, self.tier, stage1_residency)?
            } else {
                (s.stage1)(&self.assets, self.tier)?
            }
        };
        on_event(YueEvent::StageLoaded(Stage::Stage1));
        let segments = {
            let _graph_scope = effective_cuda_graphs
                .is_disabled()
                .then(|| candle_llm::decode::cuda_graphs_scope(Some(false)));
            self.run_stage1(stage1.as_mut(), req, &prompt, total, cancel, on_event)
        };
        release(Stage::Stage1, stage1, on_event);
        let tracks = stage1_tracks(&prompt, &segments?)
            .map_err(|e| gen_core::Error::Msg(format!("{id}: {e}")))?;
        if tracks.vocals.is_empty() {
            return Err(gen_core::Error::Msg(format!(
                "{id}: stage 1 produced no audio frames"
            )));
        }
        // The reference's stage 2 asserts every code is inside codebook 0 (`offset_tok_ids`); a
        // token the allow-list admits beyond it cannot be upsampled.
        if let Some(code) = tracks
            .vocals
            .iter()
            .chain(&tracks.instrumental)
            .find(|&&c| c >= CODEBOOK_SIZE)
        {
            return Err(gen_core::Error::Msg(format!(
                "{id}: stage 1 emitted a token outside codebook 0 (code {code}), which stage 2 \
                 cannot upsample"
            )));
        }

        // Stage 2: upsample each track to the full codebook grid.
        check_cancel(cancel)?;
        let mut stage2 = {
            let _graph_scope = effective_cuda_graphs
                .is_disabled()
                .then(|| candle_llm::decode::cuda_graphs_scope(Some(false)));
            let _load_cancel = candle_llm::core_llm::install_load_cancel(Some(cancel.clone()));
            if let Some(loader) = &self.stage2_policy_loader {
                (loader)(&self.assets, self.tier, effective_cuda_graphs)?
            } else {
                (s.stage2)(&self.assets, self.tier)?
            }
        };
        on_event(YueEvent::StageLoaded(Stage::Stage2));
        let grids = {
            let _graph_scope = effective_cuda_graphs
                .is_disabled()
                .then(|| candle_llm::decode::cuda_graphs_scope(Some(false)));
            (|| {
                let mut out = Vec::with_capacity(2);
                for (track, cb0) in [
                    (Track::Vocals, &tracks.vocals),
                    (Track::Instrumental, &tracks.instrumental),
                ] {
                    check_cancel(cancel)?;
                    let grid = stage2.upsample(cb0, cancel)?;
                    grid.check_against(cb0).map_err(|e| {
                        gen_core::Error::Msg(format!("{id}: stage 2 {track:?}: {e}"))
                    })?;
                    on_event(YueEvent::TrackUpsampled(track));
                    out.push(grid);
                }
                Ok::<_, gen_core::Error>(out)
            })()
        };
        release(Stage::Stage2, stage2, on_event);
        let grids = grids?;

        // Codec decode: 16 kHz waveform + Vocos embedding per track.
        check_cancel(cancel)?;
        on_event(YueEvent::Decoding);
        let codec = (s.codec)(&self.assets)?;
        on_event(YueEvent::StageLoaded(Stage::Codec));
        let decoded: gen_core::Result<Vec<_>> =
            grids.iter().map(|g| codec.decode(g, cancel)).collect();
        release(Stage::Codec, codec, on_event);
        let mut decoded = decoded?;

        // Vocos: 44.1 kHz stems.
        check_cancel(cancel)?;
        let vocoder = (s.vocoder)(&self.assets)?;
        on_event(YueEvent::StageLoaded(Stage::Vocoder));
        let stems: gen_core::Result<Vec<Vec<f32>>> = [Track::Vocals, Track::Instrumental]
            .iter()
            .zip(&decoded)
            .map(|(&track, d)| vocoder.decode(track, &d.embedding, cancel))
            .collect();
        release(Stage::Vocoder, vocoder, on_event);
        let mut stems = stems?;
        check_cancel(cancel)?;

        // Limiter + low-band splice.
        let codec_rate = TrackPair {
            vocals: std::mem::take(&mut decoded[0].wave),
            instrumental: std::mem::take(&mut decoded[1].wave),
        };
        let instrumental = stems.pop().unwrap_or_default();
        let vocals = stems.pop().unwrap_or_default();
        let vocoder_rate = TrackPair {
            vocals,
            instrumental,
        };
        let SplicedMix {
            mut mix,
            mut vocals,
            mut instrumental,
        } = (s.splice)(&codec_rate, &vocoder_rate, req.limiter)?;
        let len = mix.len().min(vocals.len()).min(instrumental.len());
        if len == 0 {
            return Err(gen_core::Error::Msg(format!(
                "{id}: the vocoder produced no audio"
            )));
        }
        mix.truncate(len);
        vocals.truncate(len);
        instrumental.truncate(len);
        Ok(YueOutput {
            mix,
            vocals,
            instrumental,
            sample_rate: crate::vocoder::SAMPLE_RATE,
        })
    }

    /// Complete this native call with same-attempt execution metadata, retaining its original output.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_execution_report(
        &self,
        req: &YueRequest,
        cancel: &CancelFlag,
        on_event: &mut dyn FnMut(YueEvent),
    ) -> gen_core::Result<candle_audio::execution::CompletedNative<YueOutput>> {
        candle_audio::execution::capture_native(
            &crate::model::descriptor_for(self.variant),
            &|| cancel.is_cancelled(),
            || {
                self.render(req, cancel, &mut |value| {
                    candle_audio::execution::callback(|| on_event(value))
                })
            },
            |value| {
                Some(
                    candle_audio::execution::NativeOutput::pcm(&value.mix, value.sample_rate, 1)
                        .with_stems([
                            ("vocals", value.vocals.len()),
                            ("instrumental", value.instrumental.len()),
                        ]),
                )
            },
        )
    }

    /// The stage-1 decode loop: per segment, prefill its block, then step until `<EOA>` or the
    /// per-segment budget, checking `cancel` before every step.
    fn run_stage1(
        &self,
        stage1: &mut dyn crate::stage1::Stage1Model,
        req: &YueRequest,
        prompt: &crate::tokenizer::Stage1Prompt,
        total: usize,
        cancel: &CancelFlag,
        on_event: &mut dyn FnMut(YueEvent),
    ) -> gen_core::Result<Vec<Vec<u32>>> {
        // The render's sequence bound: the segment blocks this render runs, each with its budget
        // and closing `<EOA>` — what stage 1 sizes its KV cache to.
        let max_positions = crate::stage1::render_positions(
            prompt.segments.iter().take(total).map(|b| b.ids.as_slice()),
            req.decode.max_new_tokens,
        );
        stage1.begin_render(req.seed, max_positions)?;
        let mut segments = Vec::with_capacity(total);
        for (index, block) in prompt.segments.iter().take(total).enumerate() {
            check_cancel(cancel)?;
            on_event(YueEvent::SegmentStarted {
                index,
                total,
                label: block.label.clone(),
            });
            gen_core::with_prompt_encoding(
                &mut |event| match event {
                    gen_core::Progress::Loading(gen_core::LoadPhase::EncodingPrompt) => {
                        on_event(YueEvent::PromptEncodingStarted)
                    }
                    gen_core::Progress::PromptEncodingComplete => {
                        on_event(YueEvent::PromptEncodingComplete)
                    }
                    _ => unreachable!("prompt helper emits only prompt boundaries"),
                },
                || {
                    stage1.begin_segment(&SegmentStart {
                        index,
                        prompt: &block.ids,
                        guidance_scale: req.decode.guidance.scale_for(index),
                        decode: &req.decode,
                    })
                },
            )?;
            let mut tokens = Vec::new();
            while tokens.len() < req.decode.max_new_tokens as usize {
                check_cancel(cancel)?;
                match stage1.step()? {
                    Stage1Step::Token(t) => tokens.push(t),
                    Stage1Step::EndOfAudio => break,
                }
            }
            stage1.end_segment()?;
            on_event(YueEvent::SegmentFinished {
                index,
                total,
                tokens: tokens.len(),
            });
            segments.push(tokens);
        }
        Ok(segments)
    }
}

/// Rebuild the render's stage-1 sequence — each run segment's prompt block, its generated tokens
/// and the `<EOA>` that closed it (sampled or forced) — and split it with the reference `save`
/// semantics. Complete `<SOA>…<EOA>` pairs inside the prompt blocks (the ICL reference block) are
/// prompt audio, skipped as the reference skips its first pair for an audio-prompted render.
pub(crate) fn stage1_tracks(
    prompt: &crate::tokenizer::Stage1Prompt,
    generated: &[Vec<u32>],
) -> Result<TrackCodes, String> {
    let mut raw = Vec::new();
    let mut prompt_pairs = 0;
    for (block, tokens) in prompt.segments.iter().zip(generated) {
        prompt_pairs += block.ids.iter().filter(|&&t| t == EOA).count();
        raw.extend_from_slice(&block.ids);
        raw.extend_from_slice(tokens);
        raw.push(EOA);
    }
    split_raw_output(&raw, prompt_pairs)
}
