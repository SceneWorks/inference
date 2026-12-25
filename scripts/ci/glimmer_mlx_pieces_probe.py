"""Nonqualifying timing of one piece of an MLX Q8 Glimmer prompt, sealed by glimmer_kernel_probe.

It has no limits, always records accepted=false, and cannot be read as a proof.
"""
import statistics

from scripts.ci import glimmer_mlx_speed_probe as speed

POLICY = 'glimmer-draft-native-mlx-q8-pieces-cv-v1'
GUARD, LABELS = speed.GUARD, speed.LABELS
PIECES = ((8192, 512), (16896, 265))
PROMPT, FILL, TURNS = 17161, 35, 5
ARMS = ('present', 'split', 'kept_tables', 'one_ahead', 'two_ahead', 'all_ahead', 'kept_buffers')
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py', 'scripts/ci/glimmer_mlx_pieces_probe.py',
           'crates/layers/mlx-layers/src/proof_timing.rs', 'crates/layers/mlx-layers/src/glimmer_q8.rs',
           'crates/layers/mlx-layers/src/attention.rs', 'crates/layers/mlx-layers/src/prompt_attention.rs',
           'crates/layers/mlx-layers/src/prompt_attention.metal', 'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/primitives/kv_cache.rs', 'crates/llm/test-support/metal_work.rs',
           'crates/llm/mlx-llm/src/provider/glimmer.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/pieces.rs')
NOTES = ('present is the product. gpu_ms is how long the GPU was busy, and idle_ms is the rest of wall_ms.',
         'split evaluates every phase alone, so its sum is longer than present. before is what the inputs of a phase still had to compute: '
         'norms, rotary positions, K/V writes and reshapes.',
         'kept_tables keeps the FP32 scales and biases, one_ahead, two_ahead and all_ahead allow that many unfinished packed products, and '
         'kept_buffers does not release freed memory before the piece.',
         'equal says whether the logits and all K/V have the bits of present.',
         'served_ms is a whole request with one new token. fill_ms is the sum of its pieces and of the releases between them.')


def route(kind, request):
    speed.route(kind, request)
    return dict(pieces=[list(p) for p in PIECES], arms=list(ARMS), turns=TURNS)


def read_sample(sample):
    from scripts.ci.glimmer_kernel_probe import count
    if not isinstance(sample, list) or len(sample) != 5:
        raise ValueError('wrong piece probe sample')
    host, wall, gpu, kernels, buffers = sample
    count(host, 1, count(wall, 1))
    for value in (gpu, kernels, buffers):
        count(value, 1)
    return sample


def median(samples):
    host, wall, gpu, kernels, buffers = (statistics.median(column) for column in zip(*map(read_sample, samples), strict=True))
    return dict(wall_ms=round(wall/1e6, 3), host_ms=round(host/1e6, 3), gpu_ms=round(gpu/1e6, 3), idle_ms=round((wall-gpu)/1e6, 3),
                kernels=kernels, command_buffers=buffers)


def read_phases(turns):
    from scripts.ci.glimmer_kernel_probe import count
    if len(turns) != TURNS or not turns[0] or any(set(turn) != set(turns[0]) for turn in turns):
        raise ValueError('wrong piece probe phases')
    result = {}
    for name in turns[0]:
        for calls, before, own in (turn[name] for turn in turns):
            count(calls, 1)
            if len(before) != 2 or len(own) != 2:
                raise ValueError('wrong piece probe phase')
            for value in (*before, *own):
                count(value)

        def middle(part, clock, name=name):
            return round(statistics.median(turn[name][part][clock] for turn in turns)/1e6, 3)
        result[name] = dict(calls=turns[0][name][0], own_ms=middle(2, 0), own_gpu_ms=middle(2, 1), before_ms=middle(1, 0),
                            before_gpu_ms=middle(1, 1))
    return result


def read_piece(part, start, rows):
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(part, ('start', 'rows', 'arms', 'phases'), 'piece')
    if (part['start'], part['rows']) != (start, rows) or [a.get('arm') for a in part['arms']] != list(ARMS):
        raise ValueError('wrong piece probe piece')
    arms = {}
    for arm in part['arms']:
        exact(arm, ('arm', 'samples', 'peak_bytes', 'equal'), 'piece arm')
        if type(arm['equal']) is not bool or len(arm['samples']) != TURNS:
            raise ValueError('wrong piece probe arm')
        arms[arm['arm']] = dict(median(arm['samples']), peak_mb=round(count(arm['peak_bytes'], 1)/1e6, 1), equal=arm['equal'])
    return dict(start=start, rows=rows, arms=arms, phases=read_phases(part['phases']))


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    route('draft', request)
    exact(generation, ('accepted', 'served_ns', 'fill', 'pieces'), 'generation')
    if generation['accepted'] is not False or len(generation['pieces']) != len(PIECES) or len(generation['fill']) != FILL:
        raise ValueError('wrong piece probe result')
    end = fill = 0
    for start, rows, sample, release in generation['fill']:
        if start != end:
            raise ValueError('wrong piece probe fill')
        end += count(rows, 1)
        fill += read_sample(sample)[1]+count(release)
    if end != PROMPT:
        raise ValueError('wrong piece probe fill')
    total = [sum(s[2][i] for s in generation['fill']) for i in (1, 2)]
    return dict(accepted=False, served_ms=round(count(generation['served_ns'], 1)/1e6, 1), fill_ms=round(fill/1e6, 1),
                fill_gpu_ms=round(total[1]/1e6, 1), fill_release_ms=round((fill-total[0])/1e6, 1),
                pieces=[read_piece(p, *key) for p, key in zip(generation['pieces'], PIECES, strict=True)], notes=NOTES)
