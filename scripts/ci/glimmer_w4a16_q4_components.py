"""Nonqualifying short Q4KV controls, with separately varied projection and attention order."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_w4a16_components as common, glimmer_w4a8_components as shared
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w4a16-q4-components-v1'
SCRIPT = 'scripts/ci/glimmer_w4a16_q4_components.py'
SOURCES = tuple(dict.fromkeys((*common.SOURCES, SCRIPT,
    'crates/llm/candle-llm/src/primitives/step_kv_cache/glimmer_packed.rs')))
POLICY = 'glimmer-w4a16-q4-components-gpu1-v1'
POLICIES = {POLICY: shared.POLICIES['glimmer-w4a8-components-gpu1-v1']}
ARMS = ('stock', 'projection-f32', 'probability-before-value')
LAYERS = (3, 35)
TOKENS, KV, HEADS, DIM = 156, 2, 32, 128
GROUPS = HEADS // KV
PREDICTORS, HIDDEN = common.PREDICTORS, common.HIDDEN
KV_SHAPE = (1, KV, TOKENS, DIM)
META_SHAPE = (1, KV, TOKENS, 16)
QUERY_SHAPE = (1, KV, GROUPS * TOKENS, DIM)
SCORE_SHAPE = (1, KV, GROUPS * TOKENS, TOKENS)
MASS_SHAPE = (1, KV, GROUPS * TOKENS, 1)
MASKED = HEADS * TOKENS * (TOKENS - 1) // 2
LEGAL = math.prod(SCORE_SHAPE) - MASKED
PACK = {'key': (KV_SHAPE, 'bf16'), 'value': (KV_SHAPE, 'bf16'),
        'codes': (KV_SHAPE, 'u8'), 'metadata': (META_SHAPE, 'f16')}
ATTENTION = {'query': (QUERY_SHAPE, 'f32'), 'key': (KV_SHAPE, 'bf16'), 'value': (KV_SHAPE, 'bf16'),
             'scores': (SCORE_SHAPE, 'f32'), 'weights': (SCORE_SHAPE, 'f32'), 'mass': (MASS_SHAPE, 'f32'),
             'stock': (QUERY_SHAPE, 'f32'), 'candidate': (QUERY_SHAPE, 'f32')}
MAX_SCRATCH = 64 << 20
MAX_REPORT = 2 << 20
PRIOR = dict(run_id=51380674536, run_attempt=1, artifact_id=17692550532,
             artifact_sha256='0161ca09a9b8ffcf32545ac7b220d8843d036f6c0fee07e37f0540879e340ff9',
             source_sha='31d4c63314ec3805638a58a6a3c802c3b33647d3')
PRIOR_JOB = 158750504998
MISS = 'short.tap37 native row 0: max_abs 1.5 > 1.4999504089355469'
PRIOR_PLAN_SHA256 = 'dca4eb79a1b0fba2df6eba604d0659fc37a3ccd7bad5020773ad63ad0ea972ae'
PRIOR_JOB_LOG_BYTES = 117416
PRIOR_JOB_LOG_SHA256 = 'f1c5acfd9413ffbaf79b437f626f0d73acd996e63187449f89a4428dc3c5384a'
PRIOR_ASSERTION = dict(job_id=PRIOR_JOB, plan_sha256=PRIOR_PLAN_SHA256,
                       log_bytes=PRIOR_JOB_LOG_BYTES, log_sha256=PRIOR_JOB_LOG_SHA256,
                       assertion_sha256=hashlib.sha256(('ValueError: '+MISS).encode()).hexdigest())
REFERENCES = {'bf16_reference': common.REFERENCES['bf16_reference'],
              'quant_reference': dict(run_id=51236026673, run_attempt=1, artifact_id=17622869549,
                                     artifact_sha256='3a778472c8512693f91911e1902033b0d35fbdfa208706d7e66c6035ef76cba6',
                                     source_sha='a4e510aa24d74e8b14cc9a9db7ab29c5624908ef')}


def request(source):
    return dict(selection='glimmer-quant-native', source_sha=source, backend='candle-cuda', policy=POLICY,
                build='int4', mode='w4a16-q4kv', download_missing=True,
                layer_residency='resident', offload_policy='resident', **REFERENCES)


def validate_request(value):
    if value != request(value['source_sha']):
        raise ValueError('Q4KV diagnostic requires the exact frozen W4A16 Q4KV GPU1 pairing')


def verify_prior(plan):
    common.verify_prior_for(plan, PRIOR, PRIOR_JOB, 18903, PRIOR_JOB_LOG_BYTES,
                            PRIOR_JOB_LOG_SHA256, PRIOR_PLAN_SHA256, MISS)


def case():
    value, = [item for item in artifact.cases() if item['name'] == 'short']
    if len(value['input_ids']) != TOKENS or len(value['forced_ids']) != PREDICTORS-1 or value['media'] or value['position_ids'] != list(range(TOKENS+PREDICTORS-1)):
        raise ValueError('short Q4KV fixture geometry changed')
    return value


def inventory():
    files = {f'{arm}/predictor.{layer}': 2 * PREDICTORS * HIDDEN for arm in ARMS for layer in range(common.LAYERS)}
    files.update({f'{arm}/{key}.f32le': 4 * math.prod(shape)
                  for arm in ARMS for key, shape in artifact.matrix_shapes(case()).items()})
    for layer in LAYERS:
        for prefix, operands in [('pack', PACK), ('attention', ATTENTION)]:
            files.update({f'stock/{prefix}.{layer}.{key}': math.prod(shape) * {'u8': 1, 'f16': 2, 'bf16': 2, 'f32': 4}[dtype]
                          for key, (shape, dtype) in operands.items()})
    if sum(files.values()) + 16384 > MAX_SCRATCH:
        raise ValueError('Q4KV short scratch exceeds the fixed cap')
    return files


def verify_scratch(root):
    common.verify_scratch_for(root, inventory(), ARMS)


def load(q, root, prefix, layer, operands):
    torch = q.torch
    dtype = {'u8': torch.uint8, 'bf16': torch.bfloat16, 'f16': torch.float16, 'f32': torch.float32}
    return {key: torch.frombuffer(bytearray((root/'stock'/f'{prefix}.{layer}.{key}').read_bytes()),
                                  dtype=dtype[dt]).reshape(shape).to(q.DEVICE)
            for key, (shape, dt) in operands.items()}


def same_input(q, scratch, layer):
    torch = q.torch
    pack = load(q, scratch, 'pack', layer, PACK)
    attn = load(q, scratch, 'attention', layer, ATTENTION)
    joined = torch.cat((pack['key'], pack['value']), dim=-1)
    codes, scale, offset = q.fractional_quant(joined, 32)
    expected_bytes = (codes[:, ::2] | (codes[:, 1::2] << 4)).reshape(KV_SHAPE)
    metadata = pack['metadata'].reshape(-1, 2)
    actual_codes = q.unpack4(pack['codes']).reshape(-1, 32)
    actual_decoded = ((actual_codes.float() + metadata[:, 1:].float()) * metadata[:, :1].float()).reshape(joined.shape).bfloat16()
    source_decoded = ((codes.float() + offset.float()) * scale.float()).reshape(joined.shape).bfloat16()
    key, value = attn['key'], attn['value']
    compare = lambda got, expected: common.compare(torch, got, expected)
    packing = dict(codes=compare(pack['codes'], expected_bytes), scale=compare(metadata[:, :1], scale),
                   offset=compare(metadata[:, 1:], offset), decoded_key=compare(key, source_decoded[..., :DIM]),
                   decoded_value=compare(value, source_decoded[..., DIM:]),
                   actual_bytes_key=compare(key, actual_decoded[..., :DIM]),
                   actual_bytes_value=compare(value, actual_decoded[..., DIM:]))
    # The native grouped matmul used [KV, group*query, head_dim], with the
    # complete 156-key tile. Reconstruct the exact legal prefix independently.
    positions = torch.arange(TOKENS, device=q.DEVICE)
    blocked = (positions[None, :] > positions[:, None])[None, None, None].expand(1, KV, GROUPS, TOKENS, TOKENS).reshape(SCORE_SHAPE)
    scores = attn['scores']
    weights = attn['weights']
    if (not bool((scores[blocked] == -1e30).all()) or not bool((weights[blocked] == 0).all())
            or int(blocked.sum()) != MASKED):
        raise ValueError('actual Q4 short mask differs from its frozen legal prefix')
    query = attn['query'].reshape(KV, GROUPS * TOKENS, DIM)
    values = value.float().reshape(KV, TOKENS, DIM)
    independent_scores = torch.bmm(query, key.float().reshape(KV, TOKENS, DIM).transpose(1, 2)).mul_(DIM**-.5).reshape(SCORE_SHAPE)
    independent_scores.masked_fill_(blocked, -float('inf'))
    # Compare probabilities-before-V on the exact native score input, then
    # on independently calculated Q/K scores, holding actual decoded V fixed.
    def contract(probs):
        return torch.bmm(probs.reshape(KV, GROUPS * TOKENS, TOKENS), values).reshape(QUERY_SHAPE)
    same_scores = contract(scores.softmax(-1))
    independent = contract(independent_scores.softmax(-1))
    stock = attn['stock'].bfloat16()
    candidate = attn['candidate'].bfloat16()
    source = dict(scores=compare(scores[~blocked], independent_scores[~blocked]),
                  weights=compare(weights, (scores - scores.amax(-1, keepdim=True)).exp()),
                  mass=compare(attn['mass'], weights.sum(-1, keepdim=True)),
                  same_scores_stock=compare(stock, same_scores.bfloat16()),
                  same_scores_candidate=compare(candidate, same_scores.bfloat16()),
                  source_stock=compare(stock, independent.bfloat16()),
                  source_candidate=compare(candidate, independent.bfloat16()),
                  stock_to_candidate=compare(stock, candidate))
    return dict(pack=packing, attention=source, mask=dict(legal=LEGAL, blocked=MASKED))


def main(plan_path, snapshot, quant_root, scratch, report_path):
    plan, plan_sha, q, uuid, checkpoint = shared.guarded_reference(
        plan_path, snapshot, scratch, POLICIES, validate_request, verify_scratch)
    cfg, weights, scalars, _, _ = checkpoint
    torch = q.torch
    if any(cfg['text_config']['layer_types'][i] == 'sliding_attention' for i in LAYERS):
        raise ValueError('Q4 witnesses require exact global layers')
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'int4', 'w4a16-q4kv', scalars)
    with torch.inference_mode():
        predictors, reference_hashes = common.compare_predictors(q, ref, case(), quant_root, scratch, ARMS)
        comparisons = {str(layer): same_input(q, scratch, layer) for layer in LAYERS}
    torch.cuda.synchronize()
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, prior=PRIOR, prior_assertion=PRIOR_ASSERTION,
                  first_stock_failure=MISS, device_uuid=uuid, torch=str(torch.__version__),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  predictor_reference_sha256=reference_hashes, predictors=predictors, same_input=comparisons,
                  original_short_gates=common.report_rows(scratch, quant_root, case(), ARMS, MISS),
                  scratch={name: digest(scratch/name) for name in inventory()})
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('Q4KV short report exceeds cap')
    write(report_path, report)


def verify_compact(plan, report, plan_sha, quant_root):
    fields = {'schema', 'accepted', 'plan_sha256', 'prior', 'prior_assertion', 'first_stock_failure', 'device_uuid', 'torch',
              'peak_allocated_bytes', 'peak_reserved_bytes', 'predictor_reference_sha256', 'predictors',
              'same_input', 'original_short_gates', 'scratch'}
    if (set(report) != fields or report['accepted'] is not False
            or (report['schema'], report['plan_sha256'], report['prior'], report['prior_assertion'], report['first_stock_failure'], report['device_uuid'], report['torch']) !=
            (SCHEMA, plan_sha, PRIOR, PRIOR_ASSERTION, MISS, plan['policy']['cudaDeviceUuid'], '2.11.0+cu130')
            or plan['w4a16_control']['prior_assertion'] != PRIOR_ASSERTION):
        raise ValueError('wrong Q4KV short diagnostic report identity')
    if (set(report['scratch']) != set(inventory()) or len(canonical(report)) > MAX_REPORT
            or any(not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value) for value in report['scratch'].values())):
        raise ValueError('wrong Q4KV short report scratch identity or cap')
    if (any(type(report[key]) is not int for key in ('peak_allocated_bytes', 'peak_reserved_bytes'))
            or not 0 < report['peak_allocated_bytes'] <= report['peak_reserved_bytes'] <= plan['policy']['childGpuCapBytes']):
        raise ValueError('wrong Q4KV short independent memory evidence')
    common.verify_predictor_report(report, quant_root, case(), ARMS)
    common.verify_gate_rows(report['original_short_gates'], quant_root, case(), ARMS, MISS)
    if set(report['same_input']) != {str(layer) for layer in LAYERS}:
        raise ValueError('missing Q4KV short actual same-input witnesses')
    pack_counts = dict(codes=math.prod(KV_SHAPE), scale=math.prod(META_SHAPE)//2, offset=math.prod(META_SHAPE)//2,
                       decoded_key=math.prod(KV_SHAPE), decoded_value=math.prod(KV_SHAPE),
                       actual_bytes_key=math.prod(KV_SHAPE), actual_bytes_value=math.prod(KV_SHAPE))
    output = math.prod(QUERY_SHAPE)
    attention_counts = dict(scores=LEGAL, weights=math.prod(SCORE_SHAPE), mass=math.prod(MASS_SHAPE),
                            same_scores_stock=output, same_scores_candidate=output, source_stock=output,
                            source_candidate=output, stock_to_candidate=output)
    for witness in report['same_input'].values():
        if set(witness) != {'pack', 'attention', 'mask'} or witness['mask'] != dict(legal=LEGAL, blocked=MASKED):
            raise ValueError('wrong Q4KV short legal scope')
        for family, counts in [('pack', pack_counts), ('attention', attention_counts)]:
            if set(witness[family]) != set(counts):
                raise ValueError('incomplete Q4KV short same-input operands')
            for key, count in counts.items():
                common.verify_metrics(witness[family][key], count)


def verify_report(plan, report, plan_sha, quant_root, scratch):
    verify_scratch(scratch)
    verify_compact(plan, report, plan_sha, quant_root)
    if report['scratch'] != {name: digest(scratch/name) for name in inventory()}:
        raise ValueError('Q4KV short scratch changed')
    if not artifact.equivalent(report['original_short_gates'], common.report_rows(scratch, quant_root, case(), ARMS, MISS)):
        raise ValueError('Q4KV original short gates changed before sealing')
    for arm, rows in report['predictors'].items():
        for layer, item in rows.items():
            if item['sha256'] != common.predictor_digest(scratch/arm/f'predictor.{layer}'):
                raise ValueError('Q4KV actual predictor digest changed')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
