use super::*;

fn turn(backend: Backend) -> Request {
    Request {
        backend,
        prompt_tokens: 15_360,
        max_new_tokens: 1024,
        image_patches: 0,
        chunk_tokens: 128,
        draft_tokens: 0,
        adapter_bytes: 0,
        live_cache_bytes: 0,
        device_workspace_bytes: 0,
    }
}

#[test]
fn metal_budgets_the_widest_text_projection_even_for_a_single_turn() {
    let mut prompt = turn(Backend::Mlx);
    prompt.prompt_tokens = 128;
    prompt.max_new_tokens = 1;
    let worst = Config::parse(include_bytes!("../config/params.json"))
        .unwrap()
        .tensors()
        .into_iter()
        .filter(|(key, spec)| {
            key.starts_with("layers.") && key.ends_with(".weight") && spec.dtype == "BF16"
        })
        .map(|(_, spec)| spec.shape.iter().product::<usize>())
        .max()
        .unwrap();
    assert_eq!(worst, HIDDEN_SIZE * INTERMEDIATE_SIZE);
    let widened = (4 * (worst + 128 * (HIDDEN_SIZE + INTERMEDIATE_SIZE))) as u64;
    let plan = prompt.plan().unwrap();
    assert!(plan.workspace_bytes >= widened);
    assert!(prompt.admit(plan.required_bytes - widened).is_err());
}

#[test]
fn pinned_physical_weights_and_staging_precede_upload() {
    let payload: u64 = super::super::snapshot::manifest()
        .shards
        .iter()
        .map(|s| s.size - s.header_size.unwrap() - 8)
        .sum();
    for backend in [Backend::Mlx, Backend::Cuda] {
        let plan = load_plan(backend).unwrap();
        assert_eq!(plan.source_bytes, payload);
        assert!(plan.resident_bytes < payload);
        assert!(plan.peak_bytes > payload);
        plan.admit(plan.peak_bytes).unwrap();
        assert!(plan.admit(plan.peak_bytes - 1).is_err());
    }
}

#[test]
fn expanded_coordinator_window_prices_two_states_and_refuses_one_byte_short() {
    for backend in [Backend::Mlx, Backend::Cuda] {
        let request = turn(backend);
        let plan = request.plan().unwrap();
        assert_eq!(layout().sparse_layers, 8);
        assert_eq!(layout().recurrent_layers, 32);
        assert_eq!(
            plan.required_bytes,
            2 * plan.cache_bytes + plan.workspace_bytes
        );
        assert_eq!(request.admit(plan.required_bytes).unwrap(), plan);
        let Err(Error::RequestResourceExhausted(evidence)) = request.admit(plan.required_bytes - 1)
        else {
            panic!("expected an admission refusal");
        };
        assert_eq!(evidence.prompt_tokens, 15_360);
        assert_eq!(evidence.max_new_tokens, 1024);
        assert_eq!(evidence.max_context_tokens, MAX_POSITION_EMBEDDINGS);
        assert!(!evidence.mid_request);
        assert_eq!(evidence.required_bytes, plan.required_bytes);
        assert_eq!(evidence.available_bytes, plan.required_bytes - 1);
    }
}

#[test]
fn image_adapter_draft_and_previous_cache_charge_their_own_peak() {
    let mut request = turn(Backend::Mlx);
    let text = request.plan().unwrap();
    request.image_patches = (IMAGE_SIZE / PATCH_SIZE).pow(2);
    let image = request.plan().unwrap();
    assert!(image.required_bytes > text.required_bytes);
    request.draft_tokens = MTP_DEPTH;
    let draft = request.plan().unwrap();
    assert!(draft.required_bytes > image.required_bytes + 2 * image.cache_bytes);
    request.adapter_bytes = 111;
    request.device_workspace_bytes = 222;
    request.live_cache_bytes = text.cache_bytes;
    let plan = request.plan().unwrap();
    assert_eq!(plan.required_bytes, draft.required_bytes + 333);
    let resident = load_plan(request.backend).unwrap().resident_bytes;
    assert_eq!(
        plan.peak_bytes(resident).unwrap(),
        resident + text.cache_bytes + plan.required_bytes
    );
}

#[test]
fn context_limit_is_independent_of_headroom_and_additions_never_wrap() {
    let mut request = turn(Backend::Cuda);
    request.prompt_tokens = MAX_POSITION_EMBEDDINGS - request.max_new_tokens as usize;
    request.plan().unwrap();
    request.draft_tokens = 1;
    assert!(request.admit(u64::MAX).is_err());
    let request = turn(Backend::Cuda);
    for bad in [
        Request {
            prompt_tokens: usize::MAX,
            ..request
        },
        Request {
            max_new_tokens: u32::MAX,
            ..request
        },
        Request {
            image_patches: usize::MAX,
            ..request
        },
        Request {
            draft_tokens: usize::MAX,
            ..request
        },
        Request {
            live_cache_bytes: u64::MAX,
            ..request
        },
        Request {
            adapter_bytes: u64::MAX,
            ..request
        },
        Request {
            device_workspace_bytes: u64::MAX,
            ..request
        },
        Request {
            chunk_tokens: 0,
            ..request
        },
    ] {
        assert!(matches!(bad.admit(u64::MAX), Err(Error::InvalidRequest(_))));
    }
    assert!(request.plan().unwrap().peak_bytes(u64::MAX).is_err());
}
