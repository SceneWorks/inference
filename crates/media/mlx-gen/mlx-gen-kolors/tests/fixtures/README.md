# Kolors IP-Adapter-Plus CPU parity reference

The fixture contains the deterministic synthetic image, CLIP-preprocessed pixels, penultimate
vision features and 16 image projection tokens. It contains no checkpoint weights.

The upstream snapshot is [Kwai-Kolors/Kolors-IP-Adapter-Plus at 5c72aa86](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-Plus/tree/5c72aa86cd8d9d23ff406d293c5473820e09e1d9).
The successful input staging reported these immutable safetensors files.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| image_encoder/model.safetensors | 1,217,223,448 | `d7edcc04d437b513f96f8bafb66660482c169658d4587f8adbcd507607d47801` |
| ip_adapter_plus_general.safetensors | 1,013,124,448 | `e97c6ead041a08e902943ae2cb7cbdc7e0a2180c1fe5e5830ae0f5edb35116c6` |

The independent producer is `crates/media/mlx-gen/tools/dump_kolors_ip_adapter_golden.py`.
The CPU reference used torch 2.12.0, transformers 5.10.1, numpy 2.4.6, Pillow 12.2.0,
safetensors 0.7.0 and huggingface_hub 1.17.0. Both the vision checkpoint's 392 tensors
and the image projection loaded with no missing or unexpected keys. The upgraded pure-Torch
producer reproduced all four tensor payloads exactly against the earlier producer.

With those dependencies installed and that snapshot present in the standard Hugging Face hub:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python crates/media/mlx-gen/tools/dump_kolors_ip_adapter_golden.py
```

Use `--output` to write a comparison outside this directory. The committed artifact SHA-256 is
`2e1d761d7f8ff06a1389a26983b6c309ee470e02b290291c067b6bf5da58178e`.
The explicit model-proof workflow independently binds the staged source files and evaluates
preprocessing, the vision encoder and the resampler against these tensors.
