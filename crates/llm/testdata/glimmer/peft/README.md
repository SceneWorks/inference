# Muse Glimmer 1.5 adapter contract

Run `uv run crates/llm/testdata/glimmer/generate_peft.py` from the repository
root. PEFT 0.22.0 injects LoRA into PyTorch meta linears built from the
publisher's logical projection names and shapes. No model runs. The fixtures
cover local and global attention, the separate attention and MLP gates,
rank and alpha overrides, and rank-stabilized scaling. Each source revision
uses its own deterministic F32 payload. The digest covers the raw config and
weights through `canonical_adapter_digest`.

The publisher inventory in `release/glimmer-official-manifest.json` covers
config, index, all indexed weight shards, and the quantization sidecars.
To verify each build, query
`https://huggingface.co/api/models/{repository}/tree/{revision}?recursive=true`.
Compare each file size and each shard's LFS oid (SHA-256). Fetch the small
files from `https://huggingface.co/{repository}/resolve/{revision}/{path}`,
check their Git blob IDs against the tree, and hash the raw bytes with SHA-256.
The complete shard name set must equal the index's weight_map values.

The INT4 and NVFP4 fixtures bind separate exact publisher bases. They establish
file compatibility only. They do not qualify BF16 transfer or device numerics.
