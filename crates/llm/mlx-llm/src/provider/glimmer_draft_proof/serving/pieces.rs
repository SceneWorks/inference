//! The time of one real MLX Q8 request with a long prompt and one new token, with a wait after each packed
//! product of the prompt and with one of them unfinished. It accepts nothing.
use super::*;
use crate::models::llama::with_products_ahead;
use mlx_rs::memory::{clear_cache, get_active_memory, get_peak_memory, reset_peak_memory};

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-pieces-cv-v1";
/// The unfinished products of each request, in order. The first one only warms up.
const AHEAD: [usize; 7] = [1, 0, 1, 1, 0, 0, 1];

pub(in super::super) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    assert!(model.decodes_by_row() && provider.adapter_identity().is_none());
    assert_eq!(mlx_layers::glimmer_q8::PRODUCTS_AHEAD, 1);
    let ids = &proof.reference.case("long").unwrap().input_ids;
    let mut req = request(&proof.reference, "long");
    (req.speculative, req.max_new_tokens) = (Some(Speculative::Off), 1);
    let mut token = None;
    let mut requests = Vec::new();
    for ahead in AHEAD {
        // Every request reads the whole prompt.
        provider.clear_prefix_cache();
        clear_cache();
        let before = get_active_memory();
        reset_peak_memory();
        let (text, observed, _, ns) = with_products_ahead(ahead, || observe(provider, &req, false));
        assert_eq!(text.usage.prompt_tokens as usize, ids.len());
        assert!(observed.restore.is_none());
        assert_eq!(
            token.get_or_insert(observed.tokens.clone()),
            &observed.tokens
        );
        requests.push(json!([ahead, ns, get_peak_memory() - before]));
    }
    crate::provider::glimmer_proof::record::speed::publish("requests", &json!(requests));
    json!({"accepted":false,"requests":requests})
}
