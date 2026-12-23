"""Portable arithmetic and wire oracle for SW-7604 / DW-688. No model execution."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import struct

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2] / "contracts/core-llm/src/glimmer"
OUT = ROOT / "training"
SCHEMA = "devworks.rollout_interchange.v1"
JOB = "sceneworks.llm_lora_job.v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(s):
    return "sha256:" + sha(s.encode())


def canonical(domain, obj):
    return digest(domain + "\n" + json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def bits(x, size=64):
    return int.from_bytes(struct.pack("<d" if size == 64 else "<f", x), "little")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def encode_numbers(obj, size=64):
    return {key + "_bits" if type(v) is float else key:
            bits(v, size) if type(v) is float else v for key, v in obj.items()}


def write(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")


oracle = json.loads((ROOT / "chat_oracle.json").read_bytes())
prompt = oracle["default"]
date = prompt["inputs"]["current_date"]
source = (SOURCE / "chat_template.jinja").read_bytes()
native = (source.replace(b"namespace(name=tcid if tcid else '')",
                         b"namespace(name=(tcid if tcid else ''))")
          .replace(b"{{- esc(v) -}}", b"{{- esc(v | tojson) if v is number else esc(v) -}}")
          .replace(b"{%- generation %}", b"{#- generation #}")
          .replace(b"{%- endgeneration %}", b"{#- endgeneration #}"))
template = dict(tokenizer_sha256="c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
                chat_template_sha256=sha(source), renderer_id="core_llm::glimmer::Chat.v1",
                renderer_revision=f"sha256:{sha(native)}@{date}")
peft = ROOT / "peft/bf16"
cfg = json.loads((peft / "adapter_config.json").read_bytes())
adapter = digest("".join(f"{p}={sha((peft / p).read_bytes())}\n"
                         for p in ["adapter_config.json", "adapter_model.safetensors"]))
base = dict(family="glimmer", repo_id=cfg["base_model_name_or_path"], revision=cfg["revision"],
            config_sha256=sha((SOURCE / "config.json").read_bytes()), build_dtype="bf16", proof_base=False)
policy = dict(policy_version="glimmer-fixture-v1", base_family=base["family"],
              base_model_repo=base["repo_id"], base_model_revision=base["revision"],
              base_config_sha256=base["config_sha256"], adapter_digest=adapter, template=template)
permissions = dict(training_authorized=True, derived_data_authorized=True,
                   destination="local_native_training", external_use_approved=False,
                   permission_digest=digest("SW-7604 fixture only"), denied_or_quarantined=False)
common = dict(schema_version=SCHEMA, producer_repo="SceneWorks/inference",
              producer_revision="sw-7604-contract-v1", dataset_manifest_digest=digest("SW-7604 corpus"),
              fixture_digest=digest(prompt["text"]), split="training", permissions=permissions)
task = dict(task_id="reply", case_identity="glimmer-chat-default", lineage_id="sw-7604",
            suite_id="contract", suite_revision="1", grader_digest=digest("final == OK"),
            fixture_digest=common["fixture_digest"], repo_state_digest=digest("empty"),
            harness_revision=common["producer_revision"], role_digest=digest("assistant"),
            tool_schema_digest=digest("[]"))
support = dict(support_kind="top_k_top_p_filtered", temperature=1.0, top_p=0.95, top_k=64,
               presence_penalty=0.0, presence_penalty_generated_only=False,
               repetition_penalty=1.0, repetition_context=0)
grpo = dict(group_size=2, clip_eps_low=0.2, clip_eps_high=0.15, kl_beta=0.1,
            reward_std_eps=1e-8, allow_budget_exhausted=False)
# The same eight exact targets as the PEFT 0.22 fixture, spelled out for v1's list.
lora = dict(rank=cfg["r"], alpha=float(cfg["lora_alpha"]), use_rslora=True,
            target_modules=["model.language_model.layers." + name for name in (
                "0.self_attn.q_proj", "0.self_attn.k_proj", "0.self_attn.gate_proj",
                "51.self_attn.v_proj", "51.self_attn.o_proj",
                "51.mlp.gate_proj", "51.mlp.up_proj", "51.mlp.down_proj")],
            target_parameters=[], rank_pattern=cfg["rank_pattern"],
            alpha_pattern=cfg["alpha_pattern"], init_seed=1234)
optimizer = dict(lr=0.0001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
                 max_grad_norm=1.0, grad_accum_steps=1)


def job(objective, dataset_digest, spec):
    return dict(schema_version=JOB, job_id="glimmer-reference-" + objective, objective=objective,
                base=base, lora=lora, template=template, dataset_digest=dataset_digest,
                interchange_schema_version=SCHEMA, producer_revision=common["producer_revision"],
                optimizer=optimizer, grpo=spec, seed=20260902, max_steps=2,
                max_seq_len=512, memory_budget_bytes=96 * 2**30)


def job_digest(j):
    params = encode_numbers(lora)
    params = {("alpha_pattern_bits" if k == "alpha_pattern" else k):
              {name: bits(a) for name, a in v.items()} if k == "alpha_pattern" else v
              for k, v in params.items()}
    return canonical(JOB + ".identity", dict(j, base=dict(base, repo_id=base["repo_id"].lower()),
                     lora=params, optimizer=encode_numbers(optimizer), grpo=j["grpo"] and encode_numbers(grpo)))


# These token ids are in the frozen Jinja2 + publisher tokenizer history case.
# Each branch preserves the full hidden message, visible header and EOT.
completion = [328, 19669, 200023, 53, 917, 2797, 26, 200007, 200022, 140680, 328, 76976, 200023, 6304, 200008]
assert any(oracle["history"]["ids"][i:i+len(completion)] == completion for i in range(len(oracle["history"]["ids"])))
prefix = prompt["ids"]
mask = [0] * len(prefix) + [1] * len(completion)
supervised = dict(common, examples=[dict(example_id="ok", task=task, token_ids=prefix + completion,
                                      loss_mask=mask, template=template)])
sft_digest = canonical(SCHEMA + ".supervised_bundle", supervised)
sft_job = job("supervised_lora", sft_digest, None)
rl_job = job("grpo", common["dataset_manifest_digest"], grpo)
episodes, canonical_episodes, reference = [], [], []
for i, (answer, token) in enumerate([("OK", 6304), ("Update", 5797)]):
    sampled = completion[:-2] + [token, completion[-1]]
    # Two leading logits. The other 202046 logits equal -16. After top-64,
    # the 95% nucleus always includes exactly the leading pair.
    def logp(delta):
        return -math.log1p(math.exp(-delta))

    def row_delta(j, delta):
        return -delta if i and j == len(sampled) - 2 else delta

    behavior = [f32(logp(row_delta(j, 0.25))) for j in range(len(sampled))]
    current = [logp(row_delta(j, 1.0)) for j in range(len(sampled))]
    frozen = [logp(row_delta(j, -0.25)) for j in range(len(sampled))]
    reference.append(dict(current=current, frozen=frozen))
    attempt = f"attempt-{i}"
    turn = dict(turn_index=0, context_epoch=0, attempt_id=attempt, policy_version=policy["policy_version"],
                prompt_token_ids=prefix, sampled_token_ids=sampled, processed_logprobs=behavior,
                sampling_support=support, action_mask=mask, tool_receipts=[], finish_reason="stop")
    reward = dict(score=float(answer == "OK"), passed=answer == "OK", grader_digest=task["grader_digest"],
                  evidence_digest=digest(answer), reproducible=True, outcome_kind="completed")
    ep = dict(episode_id=f"episode-{i}", attempt_id=attempt, group_id="reply-v1", retry_index=0,
              task=task, policy=policy, turns=[turn], reward=reward)
    episodes.append(ep)
    ct = {("processed_logprob_bits" if k == "processed_logprobs" else k):
          [bits(x, 32) for x in v] if k == "processed_logprobs" else v for k, v in turn.items()}
    ct["sampling_support"] = dict(encode_numbers(support, 32), constraint_digest=None)
    canonical_episodes.append(dict(ep, turns=[ct], policy=dict(policy, base_model_repo=base["repo_id"].lower()),
                                   reward=encode_numbers(reward)))

rollout_digest = canonical(SCHEMA + ".rollout_bundle", dict(common, episodes=canonical_episodes))
rewards = [e["reward"]["score"] for e in episodes]
advantages = [(r - mean(rewards)) / pstdev(rewards) for r in rewards]
loss, kl, clipped = [], [], []
for adv, ep, ref in zip(advantages, episodes, reference):
    for old, cur, base_lp in zip(ep["turns"][0]["processed_logprobs"], ref["current"], ref["frozen"]):
        ratio = math.exp(cur - old)
        bounded = min(1 + grpo["clip_eps_high"], max(1 - grpo["clip_eps_low"], ratio))
        loss.append(-min(adv * ratio, adv * bounded))
        clipped.append(adv * ratio > adv * bounded)
        kl.append(math.expm1(base_lp - cur) - (base_lp - cur))
expected = dict(supervised_job_digest=job_digest(sft_job), grpo_job_digest=job_digest(rl_job),
                rollout_digest=rollout_digest, reference=reference, advantages=advantages,
                masked_ce=math.log(math.exp(0.25) + 1 + 202046 * math.exp(-16)) - 0.25,
                policy_loss=mean(loss), mean_kl=mean(kl), clipped_fraction=mean(clipped),
                total_loss=mean(loss) + grpo["kl_beta"] * mean(kl))
write("supervised_job", sft_job)
write("supervised", supervised)
write("grpo_job", rl_job)
write("rollout", dict(common, episodes=episodes))
write("expected", expected)
write("options", dict(peft_output_dir="adapter", resume_output_dir="resume", resume_from=None,
                      checkpoint_every_steps=1, export_dtype="F32", initial_policy_version=policy["policy_version"]))
write("test_authority", dict(manifest=common["dataset_manifest_digest"], approved=[sft_digest, rollout_digest],
                             permissions=permissions))

# Repack the independently generated PEFT fixture and construct a deterministic
# AdamW state without PyTorch. This exercises serialization, never an optimizer step.
def safetensors(tensors, metadata):
    header = {"__metadata__": dict(sorted(metadata.items()))}
    payload = bytearray()
    for key, (shape, raw) in sorted(tensors.items()):
        header[key] = dict(dtype="F32", shape=shape, data_offsets=[len(payload), len(payload) + len(raw)])
        payload.extend(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(encoded)) + encoded + payload


def pretty(data):
    return json.dumps(data, indent=2).encode()


weights = (peft / "adapter_model.safetensors").read_bytes()
offset = 8 + int.from_bytes(weights[:8], "little")
tensors, optimizer_tensors = {}, {}
for key, item in json.loads(weights[8:offset]).items():
    if key == "__metadata__":
        continue
    start, end = item["data_offsets"]
    shape = item["shape"]
    payload = weights[offset+start:offset+end]
    tensors[key] = optimizer_tensors["master." + key] = shape, payload
    for kind, val in [("m.", -0.125), ("v.", 0.25)]:
        optimizer_tensors[kind + key] = shape, struct.pack("<f", val) * math.prod(shape)

resume_schema = "sceneworks.llm_lora_resume.v1"
metadata = dict(optimizer_step="1", optimizer_type="adamw", schema_version=resume_schema,
                has_master_params="true")
native_config = dict(peft_version="0.22.0", peft_type="LORA", task_type="CAUSAL_LM",
                     base_model_name_or_path=base["repo_id"], revision=base["revision"],
                     r=lora["rank"], lora_alpha=lora["alpha"], use_rslora=lora["use_rslora"],
                     bias="none", inference_mode=True, target_modules=lora["target_modules"],
                     rank_pattern=lora["rank_pattern"],
                     alpha_pattern={k: float(v) for k, v in lora["alpha_pattern"].items()})
config_hash = sha(pretty(native_config))
weights_hash = sha(safetensors(tensors, {"format": "pt"}))
export_digest = digest(f"adapter_config.json={config_hash}\nadapter_model.safetensors={weights_hash}\n")
policy_state = dict(policy_version=policy["policy_version"] + "-step-1", accepted_groups=1,
                    rejected_groups=0, flat_reward_groups=0, last_committed_group_ids=["reply-v1"],
                    last_committed_episode_ids=[ep["episode_id"] for ep in episodes])
state = dict(schema_version=resume_schema, status="committed",
             job_identity_digest=expected["grpo_job_digest"], base=dict(base, repo_id=base["repo_id"].lower()),
             template=template, dataset_digest=rl_job["dataset_digest"], step=1, optimizer_step=1,
             policy_version=policy_state["policy_version"], adapter_digest=export_digest,
             peft_weights_sha256=weights_hash, peft_config_sha256=config_hash,
             rng_state=dict(seed=rl_job["seed"], step_cursor=1, draw_counter=1, stream_version="splitmix64-v1"),
             metrics=dict(loss=0.125, mean_reward=0.5, kl_divergence=0.0625, grad_norm=0.25,
                          tokens_processed=len(episodes) * len(completion)))
files = {"optimizer_state.safetensors": safetensors(optimizer_tensors, metadata),
         "policy_state.json": pretty(policy_state), "resume_state.json": pretty(state)}
checkpoint = digest(f"schema_version={resume_schema}\n" +
                    "".join(f"{name} {len(data)} {sha(data)}\n" for name, data in sorted(files.items())))
write("checkpoint", dict(checkpoint_digest=checkpoint, policy_state=policy_state, state=state,
                         optimizer_sha256=sha(files["optimizer_state.safetensors"])))
