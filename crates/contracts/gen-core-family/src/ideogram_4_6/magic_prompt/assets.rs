use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::safetensors_shards::{snapshot_shard_roots, ResolvedShardPath};
use gen_core::{Error, GenerationRequest, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;

use super::{MagicPromptSampling, MagicPromptStage, MAX_NEW_TOKENS, MODEL_ID};

pub const MAGIC_PROMPT_REPOSITORY: &str = "ideogram-ai/Ideogram-4.6-dev";
pub const MAGIC_PROMPT_REVISION: &str = "3293483fef40536b15b2edbb9696ecb870432493";
pub const ADAPTER_KEY_PREFIX: &str = "base_model.model.model.";
pub const LM_HEAD_WEIGHT_KEY: &str = "lm_head.weight";
pub const MAX_CONTEXT_TOKENS: usize = 262_144;
const DIRECTORY: &str = "magic_prompt_lora";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MagicPromptAssetRole {
    AdapterConfig,
    AdapterWeights,
    ChatTemplate,
    GenerationConfig,
    LmHead,
    ProcessorConfig,
    SystemPrompts,
    Tokenizer,
    TokenizerConfig,
}

/// Official file identity from the pinned Hub tree. Retain Hub's Git blob identity
/// and, for LFS files, the actual payload digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicPromptArtifact {
    pub role: MagicPromptAssetRole,
    pub relative_path: &'static str,
    pub bytes: u64,
    pub git_blob_sha1: &'static str,
    pub sha256: Option<&'static str>,
}

/// The nine runtime files. The upstream adapter README is documentation only.
pub const MAGIC_PROMPT_ARTIFACTS: &[MagicPromptArtifact] = &[
    MagicPromptArtifact {
        role: MagicPromptAssetRole::AdapterConfig,
        relative_path: "magic_prompt_lora/adapter_config.json",
        bytes: 1_309,
        git_blob_sha1: "3fe942f89a59dc558a761ef3a6adf8a9844ced27",
        sha256: None,
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::AdapterWeights,
        relative_path: "magic_prompt_lora/adapter_model.safetensors",
        bytes: 1_679_911_936,
        git_blob_sha1: "7c95f436fcb733f394647bc0678d18d3ae7ae41c",
        sha256: Some("a73f2f972b45270be668b60a94346869c9f9d57936a8e33961434390faf92f26"),
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::ChatTemplate,
        relative_path: "magic_prompt_lora/chat_template.jinja",
        bytes: 5_292,
        git_blob_sha1: "124386803f142761528f710e77ae483f5f8c4fc4",
        sha256: None,
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::GenerationConfig,
        relative_path: "magic_prompt_lora/generation_config.json",
        bytes: 241,
        git_blob_sha1: "875d2f2732e354d298c4de513e635a378407236a",
        sha256: None,
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::LmHead,
        relative_path: "magic_prompt_lora/lm_head.safetensors",
        bytes: 1_244_659_808,
        git_blob_sha1: "0edb1581045bd8471cf79d941374c47fb5153dfa",
        sha256: Some("5bc71a4e4ba78a9b820717c518cca0af6e94418e1fc018c239f60a8732a3e339"),
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::ProcessorConfig,
        relative_path: "magic_prompt_lora/processor_config.json",
        bytes: 1_191,
        git_blob_sha1: "33818c7f9e991ad735fd240209f4fa73e6c28c50",
        sha256: None,
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::SystemPrompts,
        relative_path: "magic_prompt_lora/system_prompts.json",
        bytes: 3_589,
        git_blob_sha1: "6850152f13c1414ef08dabac7ec46ecdb474f3d6",
        sha256: None,
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::Tokenizer,
        relative_path: "magic_prompt_lora/tokenizer.json",
        bytes: 11_422_650,
        git_blob_sha1: "c7afbed2efcdf019f88ab0572ec29d3bf595dfe2",
        sha256: Some("be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"),
    },
    MagicPromptArtifact {
        role: MagicPromptAssetRole::TokenizerConfig,
        relative_path: "magic_prompt_lora/tokenizer_config.json",
        bytes: 735,
        git_blob_sha1: "cbf418524cf29b30ada18d4237d10930927f598e",
        sha256: None,
    },
];

#[derive(Clone, Copy, Debug)]
pub struct MagicPromptAdapterConfig {
    pub rank: usize,
    pub alpha: f32,
}

impl MagicPromptAdapterConfig {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }
}

#[derive(Debug, Deserialize)]
struct AdapterConfig {
    base_model_name_or_path: String,
    peft_type: String,
    task_type: String,
    bias: String,
    r: usize,
    lora_alpha: f32,
    lora_dropout: f32,
    target_modules: Vec<String>,
    #[serde(flatten)]
    other: BTreeMap<String, Value>,
}

impl AdapterConfig {
    fn validate(self) -> Result<MagicPromptAdapterConfig> {
        let expected_targets = [
            "qkv",
            "v_proj",
            "up_proj",
            "linear_fc2",
            "gate_proj",
            "o_proj",
            "q_proj",
            "attn.proj",
            "linear_fc1",
            "k_proj",
            "down_proj",
        ];
        if self.base_model_name_or_path != "Qwen/Qwen3-VL-8B-Instruct"
            || self.peft_type != "LORA"
            || self.task_type != "CAUSAL_LM"
            || self.bias != "none"
            || self.r != 128
            || self.lora_alpha != 32.0
            || self.lora_dropout != 0.0
            || self.target_modules.len() != expected_targets.len()
            || !expected_targets
                .iter()
                .all(|expected| self.target_modules.iter().any(|target| target == expected))
            || [
                "use_dora",
                "use_rslora",
                "use_qalora",
                "fan_in_fan_out",
                "lora_bias",
                "rank_pattern",
                "alpha_pattern",
                "target_parameters",
                "modules_to_save",
                "layer_replication",
                "alora_invocation_tokens",
            ]
            .iter()
            .filter_map(|key| self.other.get(*key))
            .any(|value| match value {
                Value::Null | Value::Bool(false) => false,
                Value::Array(items) => !items.is_empty(),
                Value::Object(items) => !items.is_empty(),
                _ => true,
            })
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt adapter_config.json does not match the official Qwen3-VL rank-128 adapter"
            )));
        }
        Ok(MagicPromptAdapterConfig {
            rank: self.r,
            alpha: self.lora_alpha,
        })
    }
}

#[derive(Debug, Deserialize)]
struct GenerationConfig {
    eos_token_id: [i32; 2],
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
}

impl GenerationConfig {
    fn validate(self) -> Result<Self> {
        if self.eos_token_id != [151645, 151643]
            || !self.do_sample
            || self.temperature != 0.7
            || self.top_k != 20
            || self.top_p != 0.8
            || self.repetition_penalty != 1.0
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt generation_config.json does not match the official sampler"
            )));
        }
        Ok(self)
    }
}

#[derive(Debug, Deserialize)]
struct PromptText {
    text: String,
}

#[derive(Debug, Deserialize)]
struct SystemPrompts {
    text_to_image_brief: PromptText,
    text_to_image_caption: PromptText,
    image_to_image: PromptText,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicPromptProcessorConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

#[derive(Debug, Deserialize)]
struct ProcessorConfig {
    processor_class: String,
    image_processor: ImageProcessor,
}

#[derive(Debug, Deserialize)]
struct ImageProcessor {
    image_processor_type: String,
    do_convert_rgb: bool,
    do_normalize: bool,
    do_rescale: bool,
    do_resize: bool,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    resample: u8,
    rescale_factor: f64,
    size: ImageSize,
}

#[derive(Debug, Deserialize)]
struct ImageSize {
    shortest_edge: usize,
    longest_edge: usize,
}

impl ProcessorConfig {
    fn validate(self) -> Result<MagicPromptProcessorConfig> {
        let image = self.image_processor;
        let shape = MagicPromptProcessorConfig {
            patch_size: image.patch_size,
            temporal_patch_size: image.temporal_patch_size,
            merge_size: image.merge_size,
            min_pixels: image.size.shortest_edge,
            max_pixels: image.size.longest_edge,
        };
        let expected = MagicPromptProcessorConfig {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        };
        if self.processor_class != "Qwen3VLProcessor"
            || image.image_processor_type != "Qwen2VLImageProcessor"
            || !image.do_convert_rgb
            || !image.do_normalize
            || !image.do_rescale
            || !image.do_resize
            || image.image_mean != [0.5; 3]
            || image.image_std != [0.5; 3]
            || image.resample != 3 // Pillow BICUBIC
            || (image.rescale_factor - 1.0 / 255.0).abs() > f64::EPSILON
            || shape != expected
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt processor_config.json does not match the official Qwen3-VL image processor"
            )));
        }
        Ok(shape)
    }
}

#[derive(Debug, Deserialize)]
struct TokenizerConfig {
    tokenizer_class: String,
    processor_class: String,
    model_max_length: usize,
    eos_token: String,
    pad_token: String,
    add_prefix_space: bool,
    split_special_tokens: bool,
    clean_up_tokenization_spaces: bool,
}

impl TokenizerConfig {
    fn validate(self) -> Result<()> {
        if self.tokenizer_class != "Qwen2Tokenizer"
            || self.processor_class != "Qwen3VLProcessor"
            || self.model_max_length != MAX_CONTEXT_TOKENS
            || self.eos_token != "<|im_end|>"
            || self.pad_token != "<|endoftext|>"
            || self.add_prefix_space
            || self.split_special_tokens
            || self.clean_up_tokenization_spaces
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt tokenizer_config.json does not match the official tokenizer"
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct MagicPromptAssets {
    pub directory: PathBuf,
    pub adapter: MagicPromptAdapterConfig,
    pub processor: MagicPromptProcessorConfig,
    paths: BTreeMap<MagicPromptAssetRole, ResolvedShardPath>,
    generation: GenerationConfig,
    system: SystemPrompts,
}

impl MagicPromptAssets {
    /// Open metadata from an already admitted snapshot, without loading learned tensors.
    /// Accept regular members in that snapshot and Hub links into its own repository's blobs.
    pub fn load(root: &Path) -> Result<Self> {
        use MagicPromptAssetRole::{
            AdapterConfig, GenerationConfig, ProcessorConfig, SystemPrompts, TokenizerConfig,
        };
        let roots = snapshot_shard_roots(root)?;
        let snapshot = &roots[0];
        let directory = snapshot.join(DIRECTORY);
        if std::fs::canonicalize(&directory)? != directory || !directory.is_dir() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt directory must reside in the authorized snapshot"
            )));
        }
        let mut paths = BTreeMap::new();
        for artifact in MAGIC_PROMPT_ARTIFACTS {
            let loader_path = snapshot.join(artifact.relative_path);
            let canonical_path = std::fs::canonicalize(&loader_path).map_err(|error| {
                Error::Msg(format!("{MODEL_ID}: {}: {error}", artifact.relative_path))
            })?;
            if !roots.iter().any(|root| canonical_path.starts_with(root))
                || !canonical_path.is_file()
            {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: {} is outside the authorized snapshot files",
                    artifact.relative_path
                )));
            }
            paths.insert(
                artifact.role,
                ResolvedShardPath {
                    loader_path,
                    canonical_path,
                },
            );
        }
        let adapter = read_metadata::<self::AdapterConfig>(&paths[&AdapterConfig])?.validate()?;
        let generation =
            read_metadata::<self::GenerationConfig>(&paths[&GenerationConfig])?.validate()?;
        let processor =
            read_metadata::<self::ProcessorConfig>(&paths[&ProcessorConfig])?.validate()?;
        read_metadata::<self::TokenizerConfig>(&paths[&TokenizerConfig])?.validate()?;
        let system = read_metadata::<self::SystemPrompts>(&paths[&SystemPrompts])?;
        if [
            &system.text_to_image_brief,
            &system.text_to_image_caption,
            &system.image_to_image,
        ]
        .iter()
        .any(|prompt| prompt.text.trim().is_empty())
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt contains an empty system prompt"
            )));
        }
        Ok(Self {
            directory,
            adapter,
            processor,
            paths,
            generation,
            system,
        })
    }

    /// The extension-bearing path for the backend reader. Refuse a changed symlink target.
    pub fn path(&self, role: MagicPromptAssetRole) -> Result<&Path> {
        let path = &self.paths[&role];
        if std::fs::canonicalize(&path.loader_path)? != path.canonical_path {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: Magic Prompt {role:?} changed after snapshot resolution"
            )));
        }
        Ok(&path.loader_path)
    }

    pub(super) fn system_prompt(&self, stage: MagicPromptStage) -> &str {
        let prompt = match stage {
            MagicPromptStage::TextToImageBrief => &self.system.text_to_image_brief,
            MagicPromptStage::TextToImageCaption => &self.system.text_to_image_caption,
            MagicPromptStage::ImageToImage => &self.system.image_to_image,
        };
        &prompt.text
    }

    pub(super) fn sampling(&self, req: &GenerationRequest) -> Result<MagicPromptSampling> {
        let max_new_tokens = req.enhance_max_tokens.unwrap_or(MAX_NEW_TOKENS);
        let temperature = req
            .enhance_temperature
            .unwrap_or(self.generation.temperature);
        if !(1..=MAX_NEW_TOKENS).contains(&max_new_tokens) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: enhance_max_tokens {max_new_tokens} outside supported range 1..={MAX_NEW_TOKENS}"
            )));
        }
        let max_temperature = gen_core::generator::MAX_ENHANCE_TEMPERATURE;
        if !(0.0..=max_temperature).contains(&temperature) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: enhance_temperature {temperature} outside supported range 0..={max_temperature}"
            )));
        }
        Ok(MagicPromptSampling {
            max_new_tokens,
            temperature,
            top_k: self.generation.top_k,
            top_p: self.generation.top_p,
            stop_tokens: self.generation.eos_token_id,
            seed: req.seed,
        })
    }
}

fn read_metadata<T: DeserializeOwned>(path: &ResolvedShardPath) -> Result<T> {
    use std::io::Read;
    // The largest of these JSON metadata files is under 4 KiB in the official package.
    const MAX_METADATA: u64 = 64 * 1024;
    let mut bytes = Vec::new();
    std::fs::File::open(&path.canonical_path)?
        .take(MAX_METADATA + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_METADATA {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: Magic Prompt metadata {} exceeds {MAX_METADATA} bytes",
            path.loader_path.display()
        )));
    }
    let result = serde_json::from_slice(&bytes).map_err(|error| {
        Error::Msg(format!(
            "{MODEL_ID}: Magic Prompt metadata {}: {error}",
            path.loader_path.display()
        ))
    });
    gen_core::__model_input_result!(
        result,
        "gen-core-family::ideogram_4_6::magic_prompt::read_metadata",
        Configuration,
        &[&path.loader_path]
    )
}
