use super::*;

#[derive(Default)]
struct Inventory(BTreeMap<String, TensorSpec>);

impl Inventory {
    fn add(&mut self, name: String, dtype: &'static str, shape: &[usize]) {
        let packed_mxfp4 = dtype == "U8" && name.ends_with(".weight");
        let spec = TensorSpec {
            dtype,
            shape: shape.to_vec(),
            packed_mxfp4,
        };
        let previous = self.0.insert(name, spec);
        debug_assert!(previous.is_none());
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) {
        self.add(name.into(), "BF16", shape);
    }

    /// The publisher stores the block FP8 matrices in BF16 containers.
    fn fp8(&mut self, stem: &str, rows: usize, cols: usize) {
        self.bf16(&format!("{stem}.weight"), &[rows, cols]);
        self.add(
            format!("{stem}.qscale_weight"),
            "F32",
            &[rows, cols / BLOCK_SIZE],
        );
    }

    fn connection(&mut self, prefix: &str) {
        for suffix in [
            "reader.read_logit",
            "writer.discount.retention_logit",
            "writer.write_logit",
        ] {
            self.bf16(&format!("{prefix}_connection.{suffix}"), &[RESIDUALS]);
        }
    }

    fn gdp(&mut self, p: &str) {
        let q = GDP_HEADS * GDP_KEY_DIM;
        let out = GDP_HEADS * GDP_VALUE_DIM;
        let k = q * HOUSEHOLDER_STEPS;
        let v = out * HOUSEHOLDER_STEPS;
        for (name, rows) in [
            ("wq", q),
            ("wk", k),
            ("wv", v),
            ("wo_gate", out),
            ("w_beta", GDP_HEADS * HOUSEHOLDER_STEPS),
            ("w_decay", GDP_HEADS),
        ] {
            self.bf16(&format!("{p}.{name}.weight"), &[rows, HIDDEN_SIZE]);
        }
        for (name, rows) in [("q", q), ("k", k), ("v", v)] {
            self.bf16(
                &format!("{p}.{name}_conv1d.weight"),
                &[rows, CONV_KERNEL_SIZE],
            );
        }
        self.bf16(&format!("{p}.decay.A_log"), &[GDP_HEADS]);
        self.bf16(&format!("{p}.decay.dt_bias"), &[GDP_HEADS]);
        self.bf16(&format!("{p}.o_norm.weight"), &[out]);
        self.bf16(&format!("{p}.wo.weight"), &[HIDDEN_SIZE, out]);
    }

    fn sparse_attention(&mut self, p: &str) {
        let q = NUM_HEADS * HEAD_DIM;
        let kv = KV_HEADS * HEAD_DIM;
        self.fp8(&format!("{p}.wq"), q, HIDDEN_SIZE);
        self.fp8(&format!("{p}.wk"), kv, HIDDEN_SIZE);
        self.fp8(&format!("{p}.wv"), kv, HIDDEN_SIZE);
        self.fp8(&format!("{p}.wo"), HIDDEN_SIZE, q);
        self.fp8(
            &format!("{p}.indexer.wq_b"),
            INDEX_HEADS * INDEX_HEAD_DIM,
            HIDDEN_SIZE,
        );
        self.bf16(
            &format!("{p}.indexer.wk.weight"),
            &[INDEX_HEAD_DIM, HIDDEN_SIZE],
        );
        self.bf16(
            &format!("{p}.indexer.weights_proj.weight"),
            &[INDEX_HEADS, HIDDEN_SIZE],
        );
        for suffix in ["bias", "weight"] {
            self.bf16(&format!("{p}.indexer.k_norm.{suffix}"), &[INDEX_HEAD_DIM]);
            self.bf16(
                &format!("{p}.indexer.q_input_norm.{suffix}"),
                &[HIDDEN_SIZE],
            );
        }
    }

    fn moe(&mut self, p: &str) {
        self.add(format!("{p}.router_biases"), "F32", &[EXPERTS]);
        self.bf16(&format!("{p}.gate.weight"), &[EXPERTS, HIDDEN_SIZE]);
        self.bf16(&format!("{p}.shortcut_moe_pre_norm.weight"), &[HIDDEN_SIZE]);
        self.bf16(&format!("{p}.routed_expert_norm.weight"), &[EXPERT_LATENT]);
        self.bf16(
            &format!("{p}.routed_expert_down_proj.weight"),
            &[EXPERT_LATENT, HIDDEN_SIZE],
        );
        self.bf16(
            &format!("{p}.routed_expert_up_proj.weight"),
            &[HIDDEN_SIZE, EXPERT_LATENT],
        );
        self.fp8(
            &format!("{p}.shared_experts.w1"),
            EXPERT_HIDDEN,
            HIDDEN_SIZE,
        );
        self.fp8(
            &format!("{p}.shared_experts.w2"),
            HIDDEN_SIZE,
            EXPERT_HIDDEN,
        );
        for expert in 0..EXPERTS {
            for (name, rows, cols) in [
                ("w1", EXPERT_HIDDEN, EXPERT_LATENT),
                ("w2", EXPERT_LATENT, EXPERT_HIDDEN),
            ] {
                let stem = format!("{p}.experts.{expert}.{name}");
                self.add(format!("{stem}.weight"), "U8", &[rows, cols / 2]);
                self.add(
                    format!("{stem}.weight_scale"),
                    "U8",
                    &[rows, cols / BLOCK_SIZE],
                );
            }
        }
    }

    fn vision(&mut self) {
        let dim = VISION_HIDDEN_SIZE;
        let hidden = VISION_INTERMEDIATE_SIZE;
        self.bf16("vision_encoder.ln_pre.weight", &[dim]);
        self.bf16(
            "vision_encoder.patch_conv.weight",
            &[dim, 3, PATCH_SIZE, PATCH_SIZE],
        );
        for i in 0..VISION_LAYERS {
            let p = format!("vision_encoder.transformer.layers.{i}");
            self.bf16(&format!("{p}.attention_norm.weight"), &[dim]);
            self.bf16(&format!("{p}.ffn_norm.weight"), &[dim]);
            for name in ["wq", "wk", "wv", "wo"] {
                self.bf16(&format!("{p}.attention.{name}.weight"), &[dim, dim]);
            }
            for (name, shape) in [
                ("w1", [hidden, dim]),
                ("w2", [dim, hidden]),
                ("w3", [hidden, dim]),
            ] {
                self.bf16(&format!("{p}.feed_forward.{name}.weight"), &shape);
            }
        }
        self.bf16("pre_mm_projector_norm.weight", &[dim]);
        self.bf16(
            "patch_merger.merging_layer.weight",
            &[dim, dim * SPATIAL_MERGE_SIZE.pow(2)],
        );
        self.bf16("vision_language_adapter.w_in.weight", &[HIDDEN_SIZE, dim]);
        self.bf16(
            "vision_language_adapter.w_out.weight",
            &[HIDDEN_SIZE, HIDDEN_SIZE],
        );
    }
}

pub(super) fn inventory(config: &Config) -> BTreeMap<String, TensorSpec> {
    let mut spec = Inventory::default();
    spec.bf16("tok_embeddings.weight", &[VOCAB_SIZE, HIDDEN_SIZE]);
    spec.bf16("output.weight", &[VOCAB_SIZE, HIDDEN_SIZE]);
    spec.bf16("norm.weight", &[HIDDEN_SIZE]);
    spec.bf16("wide_residual_readout.read_logit", &[RESIDUALS]);
    for (i, layer) in config.layers().iter().enumerate() {
        let p = format!("layers.{i}");
        if matches!(layer, Layer::Gdp | Layer::SparseAttention) {
            spec.connection(&format!("{p}.attention"));
            spec.bf16(&format!("{p}.attention_norm.weight"), &[HIDDEN_SIZE]);
        }
        // A shortcut MoE belongs to the preceding attention layer on disk.
        let p = if *layer == Layer::Moe {
            format!("layers.{}", i - 1)
        } else {
            p
        };
        if matches!(layer, Layer::Dense | Layer::Moe) {
            spec.connection(&format!("{p}.ffn"));
            spec.bf16(&format!("{p}.ffn_norm.weight"), &[HIDDEN_SIZE]);
        }
        match layer {
            Layer::Gdp => spec.gdp(&format!("{p}.attention")),
            Layer::SparseAttention => spec.sparse_attention(&format!("{p}.attention")),
            Layer::Dense => {
                spec.fp8(&format!("{p}.ffn.ffn.w1"), INTERMEDIATE_SIZE, HIDDEN_SIZE);
                spec.fp8(&format!("{p}.ffn.ffn.w2"), HIDDEN_SIZE, INTERMEDIATE_SIZE);
            }
            Layer::Moe => {
                spec.moe(&p);
                spec.bf16(&format!("{p}.shortcut_moe_reader.read_logit"), &[RESIDUALS]);
            }
        }
    }
    // Three autoregressive draft steps reuse one physical block.
    for name in [
        "mtp_norm",
        "mtp_norm_e",
        "mtp_norm_h",
        "mtp_layers.0.attention_norm",
        "mtp_layers.0.ffn_norm",
    ] {
        spec.bf16(&format!("{name}.weight"), &[HIDDEN_SIZE]);
    }
    spec.fp8("mtp_linear", HIDDEN_SIZE, 2 * HIDDEN_SIZE);
    spec.sparse_attention("mtp_layers.0.attention");
    spec.moe("mtp_layers.0");
    spec.vision();
    spec.0
}
