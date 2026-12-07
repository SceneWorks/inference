//! Shared resident renderer components for the full Bernini and renderer-only providers.

use std::collections::HashMap;
use std::path::Path;

use crate::ProviderVae;
use candle_gen::candle_core::{DType, Device};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::{AdapterSpec, CancelFlag, MoeExpert};
use candle_gen::{CandleError, Result as CResult};
use candle_gen_wan::config::{TextEncoderConfig, TransformerConfig, Vae16Config};
use candle_gen_wan::text_encoder::Umt5Encoder;
use candle_gen_wan::transformer::WanTransformer;
use gen_core_tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};

/// The loader applies the selected stack, but does not retain a byte-bound record of the
/// per-expert targets and strengths. A completed adapted render cannot claim exact identity.
pub(crate) fn capture_renderer_execution<G: candle_gen::gen_core::Generator + ?Sized>(
    generator: &G,
    req: &candle_gen::gen_core::GenerationRequest,
    on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    selected_adapter_count: usize,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_with(generator, req, on_progress, || {
        candle_gen::execution::unobserved_adapters(
            selected_adapter_count,
            "candle-gen-bernini renderer",
        );
    })
}

const COMPONENT_PLAN: [(&str, DType); 4] = [
    ("text_encoder", DType::F32),
    ("transformer", DType::BF16),
    ("transformer_2", DType::BF16),
    ("vae", DType::F32),
];

/// The heavy resident renderer state. Each provider owns its own lazy `Arc` cache of this state.
pub(crate) struct RendererComponents {
    pub(crate) te: Umt5Encoder,
    pub(crate) high: WanTransformer,
    pub(crate) low: WanTransformer,
    pub(crate) vae: ProviderVae,
    pub(crate) tok: TextTokenizer,
}

/// Load both Bernini experts with cooperative cancellation checkpoints and guaranteed
/// drop-before-sync cleanup (`WGT-5`, `PIPE-15`).
///
/// If cancellation or an error occurs before, during, or right after either expert loads, every
/// acquired expert drops FIRST and `sync()` drains the device pool before returning so no partial
/// weights remain resident and a subsequent request can run cleanly.
pub(crate) fn stage_dual_experts_cancelable<E>(
    cancel: &CancelFlag,
    load_high: impl FnOnce() -> CResult<E>,
    load_low: impl FnOnce() -> CResult<E>,
    sync: impl FnOnce(),
) -> CResult<(E, E)> {
    let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(sync);
    cancel.check_or(|| CandleError::Canceled)?;
    let high = load_high()?;
    cancel.check_or(|| CandleError::Canceled)?;
    let low = load_low()?;
    cancel.check_or(|| CandleError::Canceled)?;
    guard.commit();
    Ok((high, low))
}

impl RendererComponents {
    /// Load one staging `VarBuilder` at a time, preserving the A14B resident-load order.
    #[allow(dead_code)]
    pub(crate) fn load(
        root: &Path,
        device: &Device,
        provider_id: &str,
        adapters: &[AdapterSpec],
    ) -> CResult<Self> {
        Self::load_cancelable(root, device, provider_id, adapters, &CancelFlag::new())
    }

    /// Cancellation-aware counterpart of [`Self::load`]: checks `cancel` at every component and
    /// expert boundary, dropping partial components and synchronizing the device on abort so the
    /// generator's cached slot stays `None` (unpoisoned) for subsequent requests (`WGT-5`, `PIPE-15`).
    pub(crate) fn load_cancelable(
        root: &Path,
        device: &Device,
        provider_id: &str,
        adapters: &[AdapterSpec],
        cancel: &CancelFlag,
    ) -> CResult<Self> {
        let sync_device = device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device),
            );
        });
        cancel.check_or(|| CandleError::Canceled)?;
        let component = |index: usize| -> CResult<VarBuilder<'static>> {
            cancel.check_or(|| CandleError::Canceled)?;
            let (subdir, dtype) = COMPONENT_PLAN[index];
            let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
            crate::weight_plan::compile_component_weight_plan(
                &crate::weight_plan::component_load_plan(subdir),
                subdir,
                &candle_gen::gen_core::WeightsSource::Dir(root.join(subdir)),
                None,
                None,
                cancel,
                &mut hooks,
            )?;
            cancel.check_or(|| CandleError::Canceled)?;
            let vb = candle_gen::component_vb(root, subdir, dtype, device, provider_id)?;
            cancel.check_or(|| CandleError::Canceled)?;
            Ok(vb)
        };
        let te = Umt5Encoder::new(&TextEncoderConfig::umt5_xxl(), component(0)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let dit_cfg = TransformerConfig::t2v_14b();
        let sync_dev_experts = device.clone();
        let ((high, high_applied), (low, low_applied)) = stage_dual_experts_cancelable(
            cancel,
            || {
                load_expert(
                    root,
                    device,
                    provider_id,
                    "transformer",
                    &dit_cfg,
                    adapters,
                    MoeExpert::High,
                    cancel,
                )
            },
            || {
                load_expert(
                    root,
                    device,
                    provider_id,
                    "transformer_2",
                    &dit_cfg,
                    adapters,
                    MoeExpert::Low,
                    cancel,
                )
            },
            move || {
                let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(sync_dev_experts),
                );
            },
        )?;
        cancel.check_or(|| CandleError::Canceled)?;
        if !adapters.is_empty()
            && high_applied.is_some()
            && low_applied.is_some()
            && high_applied.unwrap_or_default() + low_applied.unwrap_or_default() == 0
        {
            return Err(CandleError::Msg(format!(
                "{provider_id}: selected adapter stack matched no projection on either Bernini expert"
            )));
        }
        let vae = ProviderVae::new_with_encoder(&Vae16Config::wan21(), component(3)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let tok =
            TextTokenizer::from_file(root.join("tokenizer/tokenizer.json"), tokenizer_config())
                .map_err(|e| CandleError::Msg(tokenizer_error(provider_id, &e.to_string())))?;
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        Ok(Self {
            te,
            high,
            low,
            vae,
            tok,
        })
    }

    /// Streamed counterpart of [`Self::load_cancelable`]: loads both A14B experts with
    /// [`WanTransformer::new_streamed`] backed by `CandleBlockStack` so only `window_size` blocks
    /// are materialized on the device at once. Refuses runtime adapters fail-closed.
    pub(crate) fn load_cancelable_streamed(
        root: &Path,
        device: &Device,
        provider_id: &str,
        adapters: &[AdapterSpec],
        window_size: usize,
        cancel: &CancelFlag,
    ) -> CResult<Self> {
        if !adapters.is_empty() {
            return Err(CandleError::Msg(format!(
                "{provider_id}: transformer block streaming does not support runtime adapters"
            )));
        }
        let sync_device = device.clone();
        let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device),
            );
        });
        cancel.check_or(|| CandleError::Canceled)?;
        let component = |index: usize| -> CResult<VarBuilder<'static>> {
            cancel.check_or(|| CandleError::Canceled)?;
            let (subdir, dtype) = COMPONENT_PLAN[index];
            let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
            crate::weight_plan::compile_component_weight_plan(
                &crate::weight_plan::component_load_plan(subdir),
                subdir,
                &candle_gen::gen_core::WeightsSource::Dir(root.join(subdir)),
                None,
                None,
                cancel,
                &mut hooks,
            )?;
            cancel.check_or(|| CandleError::Canceled)?;
            let vb = candle_gen::component_vb(root, subdir, dtype, device, provider_id)?;
            cancel.check_or(|| CandleError::Canceled)?;
            Ok(vb)
        };
        let te = Umt5Encoder::new(&TextEncoderConfig::umt5_xxl(), component(0)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let dit_cfg = TransformerConfig::t2v_14b();
        let sync_dev_experts = device.clone();
        let load_streamed_expert = |subdir: &str| -> CResult<WanTransformer> {
            cancel.check_or(|| CandleError::Canceled)?;
            let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
            crate::weight_plan::compile_component_weight_plan(
                &crate::weight_plan::component_load_plan(subdir),
                subdir,
                &candle_gen::gen_core::WeightsSource::Dir(root.join(subdir)),
                None,
                None,
                cancel,
                &mut hooks,
            )?;
            cancel.check_or(|| CandleError::Canceled)?;
            let files = candle_gen::sorted_safetensors(&root.join(subdir), provider_id)?;
            let dit =
                WanTransformer::new_streamed(&dit_cfg, files, DType::BF16, device, window_size)?;
            cancel.check_or(|| CandleError::Canceled)?;
            Ok(dit)
        };
        let (high, low) = stage_dual_experts_cancelable(
            cancel,
            || load_streamed_expert("transformer"),
            || load_streamed_expert("transformer_2"),
            move || {
                let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(sync_dev_experts),
                );
            },
        )?;
        cancel.check_or(|| CandleError::Canceled)?;
        let vae = ProviderVae::new_with_encoder(&Vae16Config::wan21(), component(3)?)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let tok =
            TextTokenizer::from_file(root.join("tokenizer/tokenizer.json"), tokenizer_config())
                .map_err(|e| CandleError::Msg(tokenizer_error(provider_id, &e.to_string())))?;
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        Ok(Self {
            te,
            high,
            low,
            vae,
            tok,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn load_expert(
    root: &Path,
    device: &Device,
    provider_id: &str,
    subdir: &str,
    config: &TransformerConfig,
    adapters: &[AdapterSpec],
    expert: MoeExpert,
    cancel: &CancelFlag,
) -> CResult<(WanTransformer, Option<usize>)> {
    let sync_device = device.clone();
    let guard = candle_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(move || {
        let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device),
        );
    });
    cancel.check_or(|| CandleError::Canceled)?;
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    crate::weight_plan::compile_component_weight_plan(
        &crate::weight_plan::component_load_plan(subdir),
        subdir,
        &candle_gen::gen_core::WeightsSource::Dir(root.join(subdir)),
        None,
        None,
        cancel,
        &mut hooks,
    )?;
    cancel.check_or(|| CandleError::Canceled)?;
    let specs: Vec<AdapterSpec> = adapters
        .iter()
        .filter(|spec| spec.moe_expert.is_none_or(|target| target == expert))
        .cloned()
        .collect();
    let vb = candle_gen::component_vb(root, subdir, DType::BF16, device, provider_id)?;
    cancel.check_or(|| CandleError::Canceled)?;
    if candle_gen_wan::adapters::requires_additive(&vb, &root.join(subdir), provider_id, &specs)? {
        let mut dit = WanTransformer::new(config, vb)?;
        cancel.check_or(|| CandleError::Canceled)?;
        let applied = if specs.is_empty() {
            0
        } else {
            candle_gen_wan::adapters::install_additive(&mut dit, &specs, expert)?.applied
        };
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        return Ok((dit, Some(applied)));
    }
    if specs.is_empty() {
        let dit = WanTransformer::new(config, vb)?;
        cancel.check_or(|| CandleError::Canceled)?;
        guard.commit();
        return Ok((dit, None));
    }
    drop(vb);
    cancel.check_or(|| CandleError::Canceled)?;
    let mut map = HashMap::new();
    for file in candle_gen::sorted_safetensors(&root.join(subdir), provider_id)? {
        cancel.check_or(|| CandleError::Canceled)?;
        map.extend(candle_gen::candle_core::safetensors::load(
            &file,
            &Device::Cpu,
        )?);
    }
    cancel.check_or(|| CandleError::Canceled)?;
    candle_gen_wan::adapters::merge_adapters(&mut map, &specs)?;
    cancel.check_or(|| CandleError::Canceled)?;
    let vb = VarBuilder::from_tensors(map, DType::BF16, device);
    let dit = WanTransformer::new(config, vb)?;
    cancel.check_or(|| CandleError::Canceled)?;
    guard.commit();
    Ok((dit, None))
}

fn tokenizer_config() -> TokenizerConfig {
    let te_cfg = TextEncoderConfig::umt5_xxl();
    TokenizerConfig {
        max_length: te_cfg.max_length,
        pad_token_id: te_cfg.pad_token_id,
        chat_template: ChatTemplate::None,
        pad_to_max_length: false,
    }
}

fn tokenizer_error(provider_id: &str, detail: &str) -> String {
    format!("{provider_id}: load tokenizer: {detail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::generator::ExecutionIdentity;
    use candle_gen::gen_core::{
        GenerationOutput, GenerationRequest, Generator, Image, ModelDescriptor, Progress,
    };

    struct ReportFixture(ModelDescriptor);

    impl Generator for ReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
        fn validate(&self, _req: &GenerationRequest) -> candle_gen::gen_core::Result<()> {
            Ok(())
        }
        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> candle_gen::gen_core::Result<GenerationOutput> {
            candle_gen::execution::rng_scheme("bernini-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("mock"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn both_bernini_routes_refuse_unobserved_adapter_stacks() {
        for descriptor in [crate::pipeline::descriptor(), crate::bernini::descriptor()] {
            let fixture = ReportFixture(descriptor);
            let req = GenerationRequest::default();
            let clean = capture_renderer_execution(&fixture, &req, &mut |_| {}, 0).unwrap();
            assert!(matches!(
                clean.execution,
                ExecutionIdentity::Resolved { .. }
            ));
            let adapted = capture_renderer_execution(&fixture, &req, &mut |_| {}, 2).unwrap();
            let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
                panic!("an adapted Bernini render needs an installation receipt")
            };
            assert_eq!(reason.code, "candle_execution_observation_incomplete");
            assert!(reason
                .missing_facts
                .iter()
                .any(|fact| fact.contains("selected adapter count 2")));
        }
    }

    #[test]
    fn shared_component_surface_is_exact() {
        assert_eq!(
            COMPONENT_PLAN,
            [
                ("text_encoder", DType::F32),
                ("transformer", DType::BF16),
                ("transformer_2", DType::BF16),
                ("vae", DType::F32),
            ]
        );
        let expected = TextEncoderConfig::umt5_xxl();
        let tokenizer = tokenizer_config();
        assert_eq!(tokenizer.max_length, expected.max_length);
        assert_eq!(tokenizer.pad_token_id, expected.pad_token_id);
        assert!(matches!(tokenizer.chat_template, ChatTemplate::None));
        assert!(!tokenizer.pad_to_max_length);
        assert_eq!(
            tokenizer_error("bernini", "fixture"),
            "bernini: load tokenizer: fixture"
        );
        assert_eq!(
            tokenizer_error("bernini_renderer", "fixture"),
            "bernini_renderer: load tokenizer: fixture"
        );
    }

    #[test]
    fn candle_bernini_dual_expert_cancel_releases_partial_state_and_recovers_on_next_request() {
        use std::cell::{Cell, RefCell};
        use std::sync::Mutex;

        let live = Cell::new(0usize);
        let peak = Cell::new(0usize);
        let log = RefCell::new(Vec::<&'static str>::new());

        struct Witness<'a> {
            live: &'a Cell<usize>,
            peak: &'a Cell<usize>,
            log: &'a RefCell<Vec<&'static str>>,
            drop_tag: &'static str,
        }
        impl<'a> Witness<'a> {
            fn new(
                live: &'a Cell<usize>,
                peak: &'a Cell<usize>,
                log: &'a RefCell<Vec<&'static str>>,
                born: &'static str,
                died: &'static str,
            ) -> Self {
                let now = live.get() + 1;
                live.set(now);
                if now > peak.get() {
                    peak.set(now);
                }
                log.borrow_mut().push(born);
                Self {
                    live,
                    peak,
                    log,
                    drop_tag: died,
                }
            }
        }
        impl Drop for Witness<'_> {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
                self.log.borrow_mut().push(self.drop_tag);
                let _ = self.peak.get();
            }
        }

        // Request 1: high loads, then cancel triggers during low load -> partial low + high drop
        // FIRST, then sync runs, and cached slot stays None (unpoisoned)!
        let cache: Mutex<Option<(u32, u32)>> = Mutex::new(None);
        let cancel1 = CancelFlag::new();
        let err = candle_gen::cached(&cache, || {
            let (_h, _l) = stage_dual_experts_cancelable(
                &cancel1,
                || Ok(Witness::new(&live, &peak, &log, "load-high", "drop-high")),
                || {
                    let _partial =
                        Witness::new(&live, &peak, &log, "partial-low", "drop-partial-low");
                    cancel1.cancel();
                    Err::<Witness<'_>, _>(CandleError::Canceled)
                },
                || log.borrow_mut().push("sync"),
            )?;
            Ok((1, 2))
        })
        .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert_eq!(live.get(), 0, "all acquired experts must drop on cancel");
        assert!(
            candle_gen::lock_recover(&cache).is_none(),
            "cancelled load must leave cached slot cleanly None"
        );
        assert_eq!(
            *log.borrow(),
            vec![
                "load-high",
                "partial-low",
                "drop-partial-low",
                "drop-high",
                "sync",
            ]
        );

        // Request 2: fresh CancelFlag immediately succeeds and populates cache cleanly.
        log.borrow_mut().clear();
        let fresh = CancelFlag::new();
        let loaded = candle_gen::cached(&cache, || {
            let (h, l) = stage_dual_experts_cancelable(
                &fresh,
                || {
                    Ok(Witness::new(
                        &live,
                        &peak,
                        &log,
                        "load-high-2",
                        "drop-high-2",
                    ))
                },
                || Ok(Witness::new(&live, &peak, &log, "load-low-2", "drop-low-2")),
                || log.borrow_mut().push("sync"),
            )?;
            drop((h, l));
            Ok::<_, CandleError>((10, 20))
        })
        .expect("subsequent Bernini load must succeed");
        assert_eq!(loaded, (10, 20));
        assert_eq!(live.get(), 0);
        assert!(
            !log.borrow().contains(&"sync"),
            "committed load must not fire abort cleanup"
        );

        // Slot-swap cancellation via CancellableSlot (High -> Low) enforces never-co-resident + recovery.
        let slot_live = Cell::new(0usize);
        let slot_peak = Cell::new(0usize);
        let slot_log = RefCell::new(Vec::<&'static str>::new());
        let mut slot =
            candle_gen::gen_core::weight_plan::CancellableSlot::<MoeExpert, Witness<'_>>::new();
        let cancel_swap = CancelFlag::new();
        slot.swap_to(
            MoeExpert::High,
            &cancel_swap,
            || CandleError::Canceled,
            || {
                slot_log.borrow_mut().push("sync");
                Ok(())
            },
            |_| {
                Ok(Witness::new(
                    &slot_live,
                    &slot_peak,
                    &slot_log,
                    "load-high",
                    "drop-high",
                ))
            },
        )
        .unwrap();
        let swap_err = slot
            .swap_to(
                MoeExpert::Low,
                &cancel_swap,
                || CandleError::Canceled,
                || {
                    slot_log.borrow_mut().push("sync");
                    Ok(())
                },
                |_| {
                    let w = Witness::new(&slot_live, &slot_peak, &slot_log, "load-low", "drop-low");
                    cancel_swap.cancel();
                    Ok(w)
                },
            )
            .err();
        assert!(matches!(swap_err, Some(CandleError::Canceled)));
        assert!(slot.is_empty());
        assert_eq!(slot_live.get(), 0);
        assert_eq!(slot_peak.get(), 1);
        slot.swap_to(
            MoeExpert::Low,
            &fresh,
            || CandleError::Canceled,
            || Ok(()),
            |_| {
                Ok(Witness::new(
                    &slot_live,
                    &slot_peak,
                    &slot_log,
                    "load-low-ok",
                    "drop-low-ok",
                ))
            },
        )
        .expect("subsequent Bernini slot swap must succeed");
        slot.clear::<CandleError>(|| Ok(())).unwrap();
        assert_eq!(slot_live.get(), 0);
        assert_eq!(slot_peak.get(), 1);
    }
}
