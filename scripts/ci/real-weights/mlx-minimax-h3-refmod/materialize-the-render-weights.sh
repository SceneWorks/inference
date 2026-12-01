# SW-6062 — the three MiniMaxAI/MiniMax-H3@939557dc rows a RefMod render reads, into the one
# snapshot directory MINIMAX_H3_SNAPSHOT names: the 11.638 GB `minimax-h3` slice (vae/, audio_vae/,
# FL2VA/audio_vae, tokenizer/), the 58.568 GB `minimax-h3-text-encoder` shards and the 132.6 GB
# `minimax-h3-dit` (transformer/ + transformer_ref/). A verified row is a no-op; a cold Mac fetches.
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
for model in minimax-h3 minimax-h3-text-encoder minimax-h3-dit; do
  PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "$model" --snapshot "$MINIMAX_H3_SNAPSHOT"
done
