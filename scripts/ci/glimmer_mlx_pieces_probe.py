"""Nonqualifying timing of one real MLX Q8 Glimmer request with a long prompt, sealed by glimmer_kernel_probe.

It has no limits, always records accepted=false, and cannot be read as a proof.
"""
import statistics

from scripts.ci import glimmer_mlx_speed_probe as speed

POLICY = 'glimmer-draft-native-mlx-q8-pieces-cv-v1'
GUARD, LABELS = speed.GUARD, speed.LABELS
AHEAD = (1, 0, 1, 1, 0, 0, 1)
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py', 'scripts/ci/glimmer_mlx_pieces_probe.py',
           'crates/layers/mlx-layers/src/glimmer_q8.rs',
           'crates/layers/mlx-layers/src/attention.rs', 'crates/layers/mlx-layers/src/prompt_attention.rs',
           'crates/layers/mlx-layers/src/prompt_attention.metal', 'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/provider/glimmer.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/pieces.rs')
NOTES = ('Each time is a whole request of 17,161 prompt tokens and one new token. All of them made the same token.',
         'one_ahead is the product. each_waits waits after every packed product, as before.',
         'The first request only warms up and is in neither list.')


def route(kind, request):
    speed.route(kind, request)
    return dict(ahead=list(AHEAD))


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    route('draft', request)
    exact(generation, ('accepted', 'requests'), 'generation')
    rows = generation['requests']
    if generation['accepted'] is not False or [r[0] for r in rows] != list(AHEAD) or any(len(r) != 3 for r in rows):
        raise ValueError('wrong request timing')
    for _, ns, peak in rows:
        count(ns, 1)
        count(peak, 1)

    def arm(ahead):
        times = [r[1]/1e9 for r in rows[1:] if r[0] == ahead]
        return dict(seconds=[round(t, 2) for t in times], median_seconds=round(statistics.median(times), 2),
                    peak_mb=round(max(r[2] for r in rows[1:] if r[0] == ahead)/1e6, 1))
    return dict(accepted=False, one_ahead=arm(1), each_waits=arm(0), warm_up_seconds=round(rows[0][1]/1e9, 2), notes=NOTES)
