# SW-7278 — Kandinsky ImageSR 2.0 licence evidence

Companion to `docs/licensing/sc-16665-checkpoint-licence-evidence.md`: the primary-source reads
behind the `kandinsky_imagesr_2` component row
(`crates/contracts/gen-core/src/license/components.rs`). Both components of the bundle land in
existing families (`mit` and `apache-2-0`); no family is added.

**PROVISIONAL — gathered by an agent on 2026-12-16, not yet signed off by a human.** Same status
as the sibling notes.

## `kandinsky_imagesr_2` — `kandinskylab/Kandinsky-ImageSR-2.0`

* Declaration: the model card front matter at pinned revision
  `124c46dec91d01085e2f13cb791bb8ca04ff5722` reads `license: mit`
  (<https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/raw/124c46dec91d01085e2f13cb791bb8ca04ff5722/README.md>).
* Model card License section verbatim:
  > The transformer and pipeline use the MIT License. The bundled VAE comes from the
  > Apache-2.0-licensed `black-forest-labs/FLUX.1-schnell` release.
* Code: the upstream GitHub repository `kandinskylab/kandinsky-image-sr` at commit
  `908daa1a26cf942b1ecb06a0b02cab5776e39bb6` ships the MIT License (`LICENSE`) naming
  `Copyright (c) 2026 kandinskylab` and `Copyright (c) 2026 gen-ai-team`.
* Gating: public (`gated: false`).

## Bundled VAE — `black-forest-labs/FLUX.1-schnell` (`flux1_schnell`)

* `vae/config.json` at pinned revision `124c46dec91d01085e2f13cb791bb8ca04ff5722` sets
  `"_name_or_path": "black-forest-labs/FLUX.1-schnell"`, and `SOURCE.json` sets
  `"vae_source": "black-forest-labs/FLUX.1-schnell"`.
* Covered by the existing `FLUX1_SCHNELL` (`"flux1_schnell"`, Apache-2.0) row per the
  redistributed-component rule. Provider catalogs map `kandinsky_imagesr_2` to
  `&["kandinsky_imagesr_2", "flux1_schnell"]`.

## Judgement calls, flagged

1. `retrieved` is `2026-12-16`, the day the pinned repository and Hugging Face card were read.
2. Outputs: neither MIT nor Apache-2.0 places restrictions on outputs; nothing is transcribed
   beyond the existing `mit` and `apache-2-0` families.
