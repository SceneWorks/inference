#!/usr/bin/env python3
"""Reference logits for Gemma 2 and Mistral with a four-token window.

Generate with torch 2.12.0 and transformers 5.14.1 (eager attention, CPU, f32).
The same fixed weights drive the windowed oracle, a full-attention negative control,
and both native engines. The original 12-token prompts and three cached decode
tokens exceed the local window. The packed-reader fixture uses 33 prompt tokens
to cross the retained affine cache's 32-token quantization group.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import Gemma2Config, Gemma2ForCausalLM, MistralConfig, MistralForCausalLM

ROOT = Path(__file__).parent
PROMPT = [1, 7, 4, 9, 5, 2, 12, 6, 13, 8, 15, 3]
STEPS = [11, 10, 14]
COMMON = dict(vocab_size=32, hidden_size=32, intermediate_size=64,
              num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
              head_dim=8, max_position_embeddings=128, sliding_window=4,
              tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def logits(model, prompt=PROMPT, decode_steps=STEPS):
    with torch.no_grad():
        out = model(torch.tensor([prompt]), use_cache=True)
        prompt = out.logits.flatten().tolist()
        cache = out.past_key_values
        steps = []
        for token in decode_steps:
            out = model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            steps.append(out.logits.flatten().tolist())
            cache = out.past_key_values
    return prompt, steps


def generate(name, model_class, config, seed, prompt=PROMPT, decode_steps=STEPS, weight_std=0.17):
    config._attn_implementation = 'eager'
    torch.manual_seed(seed)
    model = model_class(config).eval()
    with torch.no_grad():
        for key, param in model.named_parameters():
            if 'norm.weight' in key or 'layernorm.weight' in key:
                param.normal_(0.0 if name == 'gemma2' else 1.0, 0.05)
            else:
                param.normal_(0.0, weight_std)
    if name == 'gemma2':
        assert config.layer_types == ['sliding_attention', 'full_attention'] * 2
    else:
        assert config.sliding_window == 4
    prompt_logits, steps = logits(model, prompt, decode_steps)
    full_config = deepcopy(config)
    if name == 'gemma2':
        full_config.layer_types = ['full_attention'] * config.num_hidden_layers
    else:
        full_config.sliding_window = None
    full = model_class(full_config).eval()
    full.load_state_dict(model.state_dict())
    full_prompt, full_steps = logits(full, prompt, decode_steps)
    mutation = max(abs(a - b) for a, b in zip(prompt_logits + sum(steps, []), full_prompt + sum(full_steps, [])))
    assert mutation > 0.05, (name, mutation)
    path = ROOT / name
    path.mkdir(exist_ok=True)
    config.architectures = [model_class.__name__]
    config.to_json_file(path / 'config.json')
    weights = {key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}
    save_file(weights, path / 'model.safetensors')
    reference = dict(torch=torch.__version__, transformers=transformers.__version__, seed=seed,
                     prompt=prompt, decode_steps=decode_steps, prompt_logits=prompt_logits, decode_logits=steps,
                     full_attention_mutation_max_error=mutation,
                     weights_sha256=hashlib.sha256((path / 'model.safetensors').read_bytes()).hexdigest())
    if name == 'mistral_packed':
        reference['weight_std'] = weight_std
        reference['full_prompt_logits'] = full_prompt
        reference['full_decode_logits'] = full_steps
    (path / 'reference.json').write_text(json.dumps(reference, indent=2) + '\n')
    print(name, getattr(config, 'layer_types', 'uniform sliding'), mutation, reference['weights_sha256'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    generate('gemma2', Gemma2ForCausalLM,
             Gemma2Config(**COMMON, query_pre_attn_scalar=8,
                          attn_logit_softcapping=50.0, final_logit_softcapping=30.0,
                          rms_norm_eps=1e-6), 72071)
    generate('mistral', MistralForCausalLM, MistralConfig(**COMMON, rms_norm_eps=1e-6), 72072)
    # The retained packed Metal reader supports head widths 64/128/256. The same
    # independently computed four-token reference now exercises its actual cache route.
    packed = {**COMMON, "hidden_size": 64, "intermediate_size": 128,
              "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 64}
    generate('mistral_packed', MistralForCausalLM, MistralConfig(**packed, rms_norm_eps=1e-6), 72073,
             (PROMPT * 3)[:33], STEPS, weight_std=0.10)
