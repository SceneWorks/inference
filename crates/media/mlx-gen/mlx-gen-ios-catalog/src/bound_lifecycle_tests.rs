//! Actual BoundGenerator lifecycle path, pure fake-provider delegates only.
//! No source facts are represented as native fence/runtime evidence.
use super::*;
use std::cell::RefCell;
use std::rc::Rc;

/// Native range calls are CPU-only and process-isolated: this cheap test must
/// not mutate another parallel test's global MLX default device. A child must
/// execute exactly one actual body; zero matches cannot count as validation.
fn cpu_test(name: &str, body: impl FnOnce()) {
    const CHILD: &str = "IOS_BOUND_NATIVE_LIFECYCLE_CPU_CHILD";
    if std::env::var(CHILD).ok().as_deref() == Some(name) {
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(1 << 30, || {
            body();
            Ok(())
        })
        .unwrap();
        return;
    }
    let fqn = format!("bound::lifecycle_tests::{name}");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &fqn, "--nocapture", "--test-threads=1"])
        .env(CHILD, name)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "CPU lifecycle child {fqn} failed/zero matched: {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

#[derive(Clone, Copy)]
enum Mode {
    Good,
    RefuseConfiguration,
    LegacyOnly,
    BodyError,
    Canceled,
}
#[derive(Default)]
struct Calls {
    begin: usize,
    on_apply: usize,
    body: usize,
    finish: Vec<MemoryRunOutcome>,
    request_address: usize,
    pixels_address: usize,
    selected_in_body: bool,
}
type Shared = Rc<RefCell<Calls>>;
struct ExecutionGuard {
    calls: Shared,
    mode: Mode,
}
impl RequestExecutionGuard for ExecutionGuard {
    fn on_apply(
        &mut self,
        _execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> Result<()> {
        let mut calls = self.calls.borrow_mut();
        calls.on_apply += 1;
        calls.request_address = request as *const GenerationRequest as usize;
        calls.pixels_address = match request.conditioning.first() {
            Some(Conditioning::Reference { image, .. }) => image.pixels.as_ptr() as usize,
            _ => 0,
        };
        if matches!(self.mode, Mode::RefuseConfiguration) {
            Err(Error::Unsupported("actual configure refused".into()))
        } else {
            Ok(())
        }
    }
    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        self.calls.borrow_mut().finish.push(outcome);
        Ok(())
    }
}
struct LegacyProvider {
    descriptor: ModelDescriptor,
    contract: MemoryProviderContract,
    calls: Shared,
}
impl Generator for LegacyProvider {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.contract)
    }
    fn validate(&self, _: &GenerationRequest) -> Result<()> {
        Ok(())
    }
    // Deliberately no prepare_memory_execution override: exercise ACTUAL trait default.
    fn generate(
        &self,
        _request: &GenerationRequest,
        _: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.calls.borrow_mut().body += 1;
        Ok(GenerationOutput::Images(vec![]))
    }
}
struct Provider {
    descriptor: ModelDescriptor,
    contract: MemoryProviderContract,
    calls: Shared,
    mode: Mode,
}
impl Generator for Provider {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.contract)
    }
    fn validate(&self, _: &GenerationRequest) -> Result<()> {
        Ok(())
    }
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &MemoryRunContext,
        _plan: Option<&RenderPlan>,
    ) -> Result<Option<MemoryRunHandle<'_>>> {
        self.calls.borrow_mut().begin += 1;
        let execution = PreparedMemoryExecution::from_contract(&self.contract, context)?;
        let guard = ExecutionGuard {
            calls: self.calls.clone(),
            mode: self.mode,
        };
        Ok(Some(MemoryRunHandle::new(execution, guard)))
    }
    fn generate(
        &self,
        request: &GenerationRequest,
        _: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let mut calls = self.calls.borrow_mut();
        calls.body += 1;
        calls.selected_in_body = mlx_gen::ios_quantum::native_retirement_binding().is_some();
        assert_eq!(
            calls.request_address, request as *const GenerationRequest as usize,
            "actual delegate must see original immutable request"
        );
        match self.mode {
            Mode::BodyError => Err(Error::Unsupported("actual body error".into())),
            Mode::Canceled => Err(Error::Canceled),
            _ => Ok(GenerationOutput::Images(vec![])),
        }
    }
    fn generate_with_execution_report(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        self.generate(request, progress)?;
        CompletedGeneration::new(
            GenerationReport::from_output(GenerationOutput::Images(vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 0],
            }])),
            ExecutionIdentity::unavailable(ExecutionUnavailable {
                code: "probe_report".into(),
                detail: "probe provider has no sampler".into(),
                missing_facts: vec!["sampler".into()],
            }),
            &self.descriptor,
        )
    }
}
fn bound(
    mode: Mode,
    required: bool,
) -> (BoundGenerator, GenerationRequest, Shared, tempfile::TempDir) {
    use crate::sdxl::tests::{admit_fixture_rows, budget, candidate, fixture, DEVICE};
    let registry = crate::provider_registry().unwrap();
    let root = fixture();
    let mut candidate = candidate(&registry, root.path(), "sdxl", 512, None, "image_to_image");
    if let IosWork::Generate(request) = &mut candidate.work {
        if let Some(Conditioning::Reference { image, .. }) = request.conditioning.first_mut() {
            *image = Image {
                width: 1024,
                height: 1024,
                pixels: vec![17; 3 * 1024 * 1024],
            };
        }
    }
    let row = crate::sdxl::tests::capture(
        &registry,
        &candidate,
        crate::evidence::ANCHOR_MARGIN_FLOOR_BYTES + (1 << 20),
    );
    let mut receipt = admit_fixture_rows(
        &registry,
        std::slice::from_ref(&candidate),
        DEVICE,
        budget(),
        &[row],
    )
    .unwrap();
    receipt.native_retirement = if required {
        mlx_gen::ios_pricing::IosNativeRetirementExecution::ProviderLifecycle
    } else {
        mlx_gen::ios_pricing::IosNativeRetirementExecution::Ordinary
    };
    let request = match &candidate.work {
        IosWork::Generate(request) => request.clone(),
        _ => unreachable!(),
    };
    let descriptor = registry
        .generators()
        .map(|r| (r.descriptor)())
        .find(|d| d.id == crate::sdxl::SDXL_ID)
        .unwrap();
    let contract = registry
        .memory_strategy_contract(crate::sdxl::SDXL_ID, &receipt.spec)
        .unwrap()
        .unwrap();
    let calls = Rc::new(RefCell::new(Calls::default()));
    let delegate = calls.clone();
    let generator = receipt
        .load_generator_using(
            |_| {
                if matches!(mode, Mode::LegacyOnly) {
                    Ok(Box::new(LegacyProvider {
                        descriptor,
                        contract,
                        calls: delegate,
                    }) as Box<dyn Generator>)
                } else {
                    Ok(Box::new(Provider {
                        descriptor,
                        contract,
                        calls: delegate,
                        mode,
                    }) as Box<dyn Generator>)
                }
            },
            Box::new(|_| Ok(())),
        )
        .unwrap();
    (generator, request, calls, root)
}
#[test]
fn required_generation_establishes_real_scope_without_optional_begin_or_media_clone() {
    cpu_test(
        "required_generation_establishes_real_scope_without_optional_begin_or_media_clone",
        || {
            let (generator, request, calls, _root) = bound(Mode::Good, true);
            let expected = match request.conditioning.first() {
                Some(Conditioning::Reference { image, .. }) => image.pixels.as_ptr() as usize,
                _ => unreachable!(),
            };
            let (result, allocated) = crate::binding::tests::allocations_during(|| {
                generator.generate(&request, &mut |_| {})
            });
            result.unwrap();
            let calls = calls.borrow();
            assert_eq!((calls.begin, calls.on_apply, calls.body), (1, 1, 1));
            assert_eq!(calls.pixels_address, expected);
            assert!(
                allocated < 1024 * 1024,
                "lifecycle cloned pixel-sized media: {allocated}B"
            );
            assert!(calls.selected_in_body);
            assert_eq!(calls.finish, vec![MemoryRunOutcome::Complete]);
            assert_eq!(mlx_gen::ios_quantum::native_retirement_binding(), None);
        },
    );
}

#[test]
fn completed_execution_report_uses_the_same_admitted_provider_attempt() {
    cpu_test(
        "completed_execution_report_uses_the_same_admitted_provider_attempt",
        || {
            let (generator, request, calls, _root) = bound(Mode::Good, true);
            calls.borrow_mut().request_address = &request as *const GenerationRequest as usize;
            let completed = generator
                .generate_with_execution_report(&request, &mut |_| {})
                .unwrap();
            assert!(matches!(
                completed.execution,
                ExecutionIdentity::Unavailable { reason } if reason.code == "probe_report"
            ));
            let calls = calls.borrow();
            assert_eq!((calls.begin, calls.on_apply, calls.body), (1, 1, 1));
            let (streaming, request, stream_calls, _stream_root) = bound(Mode::Good, true);
            stream_calls.borrow_mut().request_address =
                &request as *const GenerationRequest as usize;
            let completed = streaming
                .generate_streaming_with_execution_report(&request, &mut |_| {}, &mut |_| {})
                .unwrap();
            assert!(matches!(
                completed.execution,
                ExecutionIdentity::Unavailable { reason } if reason.code == "probe_report"
            ));
            let stream_calls = stream_calls.borrow();
            assert_eq!(
                (stream_calls.begin, stream_calls.on_apply, stream_calls.body),
                (1, 1, 1)
            );
        },
    );
}
#[test]
fn completed_execution_report_propagates_failures_and_cancellation_without_receipts() {
    cpu_test(
        "completed_execution_report_propagates_failures_and_cancellation_without_receipts",
        || {
            for mode in [Mode::BodyError, Mode::Canceled] {
                let (generator, request, calls, _root) = bound(mode, true);
                calls.borrow_mut().request_address = &request as *const GenerationRequest as usize;
                for _ in 0..2 {
                    assert!(generator
                        .generate_with_execution_report(&request, &mut |_| {})
                        .is_err());
                    assert!(mlx_gen::ios_quantum::native_retirement_binding().is_none());
                }
                assert_eq!(calls.borrow().body, 2);
            }
        },
    );
}

#[test]
fn refused_or_default_unsupported_configuration_stops_before_body() {
    cpu_test(
        "refused_or_default_unsupported_configuration_stops_before_body",
        || {
            for mode in [Mode::RefuseConfiguration, Mode::LegacyOnly] {
                let (generator, request, calls, _root) = bound(mode, true);
                assert!(generator.generate(&request, &mut |_| {}).is_err());
                let calls = calls.borrow();
                assert_eq!(calls.body, 0);
                let expected_finishes = if matches!(mode, Mode::RefuseConfiguration) {
                    1
                } else {
                    0
                };
                assert_eq!(calls.finish.len(), expected_finishes);
                assert_eq!(mlx_gen::ios_quantum::native_retirement_binding(), None);
            }
        },
    );
}
#[test]
fn matched_external_configuration_is_preserved_and_not_implicitly_active() {
    cpu_test(
        "matched_external_configuration_is_preserved_and_not_implicitly_active",
        || {
            let (generator, mut request, calls, _root) = bound(Mode::Good, true);
            let mut handle = generator
                .prepare_memory_execution(&request, generator.admitted_context(), None)
                .unwrap()
                .unwrap();
            handle.apply_to_request(&mut request).unwrap();
            assert_eq!(
                mlx_gen::ios_quantum::native_retirement_binding(),
                None,
                "holding a configured execution handle alone must not change unrelated scheduling"
            );
            calls.borrow_mut().request_address = &request as *const GenerationRequest as usize;
            generator.generate(&request, &mut |_| {}).unwrap();
            assert_eq!((calls.borrow().begin, calls.borrow().on_apply), (1, 1));
            assert!(
                calls.borrow().finish.is_empty(),
                "executor must not finish a caller-owned external handle"
            );
            handle.finish(MemoryRunOutcome::Complete).unwrap();
        },
    );
}
#[test]
fn different_external_configuration_does_not_replace_actual_scope() {
    cpu_test(
        "different_external_configuration_does_not_replace_actual_scope",
        || {
            let (first, mut request, _, _first_root) = bound(Mode::Good, true);
            let mut external = first
                .prepare_memory_execution(&request, first.admitted_context(), None)
                .unwrap()
                .unwrap();
            external.apply_to_request(&mut request).unwrap();
            let (second, request, calls, _second_root) = bound(Mode::Good, true);
            second.generate(&request, &mut |_| {}).unwrap();
            assert_eq!((calls.borrow().begin, calls.borrow().on_apply), (1, 1));
            external.finish(MemoryRunOutcome::Complete).unwrap();
        },
    );
}
#[test]
fn public_registration_cannot_skip_actual_provider_configuration() {
    cpu_test(
        "public_registration_cannot_skip_actual_provider_configuration",
        || {
            let (generator, request, calls, _root) = bound(Mode::Good, true);
            let _asserted = mlx_gen::ios_quantum::ConfiguredNativeRetirement::register(
                generator.retirement_binding(),
            );
            generator.generate(&request, &mut |_| {}).unwrap();
            assert_eq!((calls.borrow().begin, calls.borrow().on_apply), (1, 1));
        },
    );
}
#[test]
fn unrelated_active_lifecycle_refuses_required_work_before_body() {
    cpu_test(
        "unrelated_active_lifecycle_refuses_required_work_before_body",
        || {
            let (generator, request, calls, _root) = bound(Mode::Good, true);
            let mut wrong = generator.retirement_binding();
            wrong.work[0] ^= 1;
            let registration = mlx_gen::ios_quantum::ConfiguredNativeRetirement::register(wrong);
            let _active = mlx_gen::ios_quantum::NativeRetirementScope::enter_configured(
                &registration.lease(),
            )
            .unwrap();
            assert!(generator.generate(&request, &mut |_| {}).is_err());
            assert_eq!((calls.borrow().begin, calls.borrow().body), (0, 0));
        },
    );
}
#[test]
fn ordinary_generation_does_not_inherit_nested_retirement_or_create_scope() {
    cpu_test(
        "ordinary_generation_does_not_inherit_nested_retirement_or_create_scope",
        || {
            let (generator, request, calls, _root) = bound(Mode::Good, false);
            calls.borrow_mut().request_address = &request as *const GenerationRequest as usize;
            let binding = generator.retirement_binding();
            let registration = mlx_gen::ios_quantum::ConfiguredNativeRetirement::register(binding);
            let _active = mlx_gen::ios_quantum::NativeRetirementScope::enter_configured(
                &registration.lease(),
            )
            .unwrap();
            generator.generate(&request, &mut |_| {}).unwrap();
            assert_eq!(
                (
                    calls.borrow().begin,
                    calls.borrow().on_apply,
                    calls.borrow().body
                ),
                (0, 0, 1)
            );
            assert!(!calls.borrow().selected_in_body);
            assert_eq!(
                mlx_gen::ios_quantum::native_retirement_binding(),
                Some(binding)
            );
        },
    );
}
#[test]
fn owned_scope_finishes_errors_and_cancellation_preserving_primary_class() {
    cpu_test(
        "owned_scope_finishes_errors_and_cancellation_preserving_primary_class",
        || {
            for mode in [Mode::BodyError, Mode::Canceled] {
                let (generator, request, calls, _root) = bound(mode, true);
                let result = generator.generate(&request, &mut |_| {});
                match mode {
                    Mode::Canceled => assert!(matches!(result, Err(Error::Canceled))),
                    _ => assert!(
                        matches!(result,Err(Error::Unsupported(reason)) if reason=="actual body error")
                    ),
                }
                assert_eq!(calls.borrow().body, 1);
                assert_eq!(calls.borrow().finish.len(), 1);
                assert_eq!(mlx_gen::ios_quantum::native_retirement_binding(), None);
            }
        },
    );
}
