//! What a decode step gains from one launch each for Q and K and from K and V read in place
//! (SW-7689). The steps before, with either part and with both run in one process on one card, and
//! their logits are compared bit for bit.
use super::*;
use glimmer_phases::Work;

/// Decode steps of one request, and the steps in a row on one kind of work in a `mixed` request.
const STEPS: usize = 48;
const VISIT: usize = 6;
const ROUNDS: usize = 4;
const DRAFT_ROUNDS: usize = 2;
/// The prompts of `pool_price::asked` whose answers run to their limit.
const PROMPTS: [(&str, &str); 2] = [("short", "long_answer"), ("long", "shrinking_group")];

pub(super) fn selected(proof: &NativeProof) -> bool {
    proof.plan["kernel_probe"].get("work").is_some()
}

pub(super) fn validate(proof: &NativeProof) {
    assert_eq!(
        proof.plan["kernel_probe"],
        json!({"work":Work::ALL.map(Work::name),"cases":PROMPTS.map(|(name, _)| name),
            "steps":STEPS,"visit":VISIT,"rounds":ROUNDS,"draft_rounds":DRAFT_ROUNDS})
    );
}

/// The work of the prompt and of each step: one kind, or visits to all four. A round starts at
/// another kind, and odd rounds visit them backwards.
fn work(kind: Option<Work>, round: usize) -> Vec<Work> {
    let visit = |step: usize| {
        let along = if round.is_multiple_of(2) { 1 } else { 3 };
        Work::ALL[(step / VISIT * along + round) % 4]
    };
    let steps = (0..STEPS).map(|step| kind.unwrap_or(visit(step)));
    std::iter::once(kind.unwrap_or(Work::After))
        .chain(steps)
        .collect()
}

pub(super) fn measure(proof: &NativeProof, provider: &LlamaProvider, device: &Device) -> Value {
    let cases = PROMPTS.map(|(name, prompt)| {
        let mut req = pool_price::asked(proof, prompt);
        req.max_new_tokens = 1 + STEPS as u32;
        let run = |kind: Option<Work>, round: usize, draft: bool, logits: bool| {
            settled(provider, device);
            glimmer_phases::capture_work(device, work(kind, round), || {
                generate_observed(provider, &req, draft, logits)
            })
        };
        provider.clear_prefix_cache();
        // Compile and warm every kernel. The later requests continue this prompt's snapshot.
        run(None, 0, true, false);
        let mut runs = Vec::new();
        let mut time = |kind: Option<Work>, round: usize, draft: bool| {
            let ((report, _), clock) = run(kind, round, draft, false);
            runs.push(
                json!({"work":kind.map_or("mixed", Work::name),"round":round,"draft":draft,
                "prompt_tokens":report["prompt_tokens"],
                "prefix_hit_tokens":report["prefix_hit_tokens"],
                "token_ids":report["token_ids"],"clock":clock}),
            );
        };
        let ends = [Work::Before, Work::After];
        for round in 0..DRAFT_ROUNDS {
            for at in 0..ends.len() {
                time(Some(ends[(at + round) % ends.len()]), round, true);
            }
        }
        let kinds = [
            Some(Work::Before),
            Some(Work::OneLaunch),
            None,
            Some(Work::InPlace),
            Some(Work::After),
        ];
        for round in 0..ROUNDS {
            for at in 0..kinds.len() {
                time(kinds[(at + round) % kinds.len()], round, false);
            }
        }
        // The logits of every token, from a prompt that did the same kind of work.
        let mut before: Option<Vec<u32>> = None;
        let drafted = ends.map(|kind| (kind, true));
        let logits = Work::ALL.map(|kind| (kind, false));
        let logits = logits.into_iter().chain(drafted).map(|(kind, draft)| {
            provider.clear_prefix_cache();
            let ((_, seen), _) = run(Some(kind), 0, draft, true);
            // The reply can end inside an accepted block.
            let rows = seen.decisions[..seen.tokens.len() * g::VOCAB_SIZE].iter();
            let bits: Vec<_> = rows.map(|v| v.to_bits()).collect();
            let first = before.get_or_insert_with(|| bits.clone());
            let differing = if first.len() == bits.len() {
                first.iter().zip(&bits).filter(|(a, b)| a != b).count()
            } else {
                bits.len()
            };
            json!({"work":kind.name(),"draft":draft,"values":bits.len(),"differing":differing})
        });
        let logits: Vec<_> = logits.collect();
        let result = json!({"case":name,"runs":runs,"logits":logits});
        println!("GLIMMER_KERNEL_PROBE {result}");
        result
    });
    json!(cases)
}

#[test]
fn glimmer_before_after_probe_visits_every_kind_of_work_equally() {
    for round in 0..ROUNDS {
        let mixed = work(None, round);
        assert_eq!((mixed.len(), mixed[0]), (1 + STEPS, Work::After));
        let visits: Vec<_> = mixed[1..].chunks(VISIT).collect();
        for pair in visits.windows(2) {
            assert!(pair[0].iter().all(|&kind| kind == pair[0][0]));
            let step = if round % 2 == 0 { 1 } else { 3 };
            assert_eq!(pair[1][0] as usize, (pair[0][0] as usize + step) % 4);
        }
        assert_eq!(visits[0][0] as usize, round);
        for kind in Work::ALL {
            assert_eq!(mixed[1..].iter().filter(|&&k| k == kind).count(), STEPS / 4);
            assert_eq!(work(Some(kind), round), [kind; 1 + STEPS]);
        }
    }
}
