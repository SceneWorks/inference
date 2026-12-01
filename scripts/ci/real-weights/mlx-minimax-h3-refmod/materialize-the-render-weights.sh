# SW-6062 — the weights a RefMod render reads, verified (a verified row is a no-op): the 11.638 GB
# `minimax-h3` slice (vae/, audio_vae/, FL2VA/audio_vae, tokenizer/) under MINIMAX_H3_SNAPSHOT, and
# a STAGED MLX tier of the DiT (both partitions) and the text encoder from SceneWorks/minimax-h3-mlx
# (`minimax-h3-mlx-<tier>` + `minimax-h3-mlx-te-<tier>`, tier = MINIMAX_H3_REFMOD_TIER, default q8).
# The render loads the tier through MINIMAX_H3_REFMOD_DIT / MINIMAX_H3_REFMOD_TE and asserts it at load
# (spec.quantize), so a mis-staged directory fails rather than rendering another tier.
set -euo pipefail
tier="${MINIMAX_H3_REFMOD_TIER:-q8}"
[[ $tier == q8 || $tier == q4 ]] || { echo "::error::MINIMAX_H3_REFMOD_TIER must be q8 or q4"; exit 1; }
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
hub="$(python3.12 scripts/release/runner_hub_cache.py)"
tiers="$hub/models--SceneWorks--minimax-h3-mlx/snapshots/137ce668c55a20bc0935fd1cf2a3de8448abb7f4"
PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model minimax-h3 --snapshot "$MINIMAX_H3_SNAPSHOT"
PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "minimax-h3-mlx-$tier" --snapshot "$tiers"
PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "minimax-h3-mlx-te-$tier" --snapshot "$tiers"
{
  echo "MINIMAX_H3_REFMOD_TIER=$tier"
  echo "MINIMAX_H3_REFMOD_DIT=$tiers/$tier/transformer"
  echo "MINIMAX_H3_REFMOD_TE=$tiers/$tier/text_encoder"
} >> "$GITHUB_ENV"
