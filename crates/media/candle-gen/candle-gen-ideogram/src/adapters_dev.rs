//! Exact Dev adapter admission and additive install for the published PEFT interchange format.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use candle_gen::candle_core::{DType, Device, Error as TensorError, Tensor};
use candle_gen::gen_core::{
    self,
    weightsmeta::{
        safetensors_reader_tensor_locations, Dtype, SafetensorsFileLayout,
        SafetensorsTensorLocation,
    },
    AdapterKind, AdapterSpec,
};
use gen_core_family::ideogram_4_6::adapters::{inspect_layout, Projection};

use crate::quant::QLinear;

fn load_tensor(
    file: &mut File,
    location: &SafetensorsTensorLocation,
    device: &Device,
) -> gen_core::Result<Tensor> {
    let header = &location.header;
    let dtype = match header.dtype {
        Dtype::BF16 => DType::BF16,
        Dtype::F16 => DType::F16,
        Dtype::F32 => DType::F32,
        Dtype::F64 => DType::F64,
        _ => {
            return Err(gen_core::Error::Msg(format!(
                "unsupported LoRA dtype for {}",
                header.name
            )))
        }
    };
    let len = usize::try_from(header.data_bytes)
        .map_err(|_| gen_core::Error::Msg(format!("LoRA payload too large: {}", header.name)))?;
    let mut bytes = vec![0; len];
    file.seek(SeekFrom::Start(location.file_offset))?;
    file.read_exact(&mut bytes)?;
    Tensor::from_raw_buffer(&bytes, dtype, &header.shape, device)
        .map_err(|error| gen_core::Error::Msg(error.to_string()))
}

fn open_adapter(path: &Path) -> gen_core::Result<(File, SafetensorsFileLayout, Vec<Projection>)> {
    let mut file = gen_core::__model_input_reader!(
        File::open(path),
        "candle-gen-ideogram::adapters_dev::open_adapter/File::open",
        ModelWeights,
        path,
        |source| File::open(source)
    )?;
    let len = file.metadata()?.len();
    let layout = safetensors_reader_tensor_locations(&mut file, len, path)?;
    let projections = inspect_layout(path, &layout, None, |name| {
        let scalar = layout
            .tensors
            .iter()
            .find(|item| item.header.name == name)
            .ok_or_else(|| gen_core::Error::Msg(format!("missing adapter scalar {name}")))?;
        load_tensor(&mut file, scalar, &Device::Cpu)?
            .to_dtype(DType::F32)
            .and_then(|t| t.reshape(()))
            .and_then(|t| t.to_scalar())
            .map_err(|error| gen_core::Error::Msg(error.to_string()))
    })?;
    Ok((file, layout, projections))
}

fn validate_spec(spec: &AdapterSpec) -> gen_core::Result<()> {
    if spec.kind != AdapterKind::Lora
        || !spec.scale.is_finite()
        || spec.pass_scales.is_some()
        || spec.moe_expert.is_some()
    {
        return Err(gen_core::Error::Unsupported(
            "Ideogram 4.6 Dev expects additive LoRA with a finite uniform strength".into(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_adapters(specs: &[AdapterSpec]) -> gen_core::Result<()> {
    for spec in specs {
        validate_spec(spec)?;
        open_adapter(&spec.path)?;
    }
    Ok(())
}

type Visitor<'a> = dyn FnMut(&str, &mut QLinear) -> candle_gen::candle_core::Result<()> + 'a;

pub(crate) fn install(
    specs: &[AdapterSpec],
    device: &Device,
    selected: impl Fn(&str) -> bool,
    mut visit: impl FnMut(&mut Visitor<'_>) -> candle_gen::candle_core::Result<()>,
) -> gen_core::Result<()> {
    let core = |error: gen_core::Error| TensorError::Msg(error.to_string());
    for spec in specs {
        validate_spec(spec)?;
        let (mut file, layout, projections) = open_adapter(&spec.path)?;
        let projections = projections
            .into_iter()
            .filter(|p| selected(&p.target.path))
            .collect::<Vec<_>>();
        let mut matched = vec![false; projections.len()];
        visit(&mut |path, layer| {
            for (index, p) in projections.iter().enumerate() {
                if path != p.target.path && path != p.target.fused_host_path().as_ref() {
                    continue;
                }
                if matched[index] {
                    candle_gen::candle_core::bail!(
                        "duplicate Ideogram Dev LoRA host for {}",
                        p.target.path
                    );
                }
                let mut factor = |leaf: &str| {
                    let key = format!("{}.{leaf}.weight", p.target.path);
                    let found = layout
                        .tensors
                        .iter()
                        .find(|entry| {
                            entry
                                .header
                                .name
                                .strip_prefix("transformer.")
                                .unwrap_or(&entry.header.name)
                                == key
                        })
                        .ok_or_else(|| TensorError::Msg(format!("missing LoRA factor {key}")))?;
                    load_tensor(&mut file, found, device)
                        .map_err(core)?
                        .to_dtype(DType::F32)
                };
                let a = factor("lora_A")?;
                let mut b = factor("lora_B")?;
                if path != p.target.path {
                    if let Some(rows) = p.target.fused_qkv_rows() {
                        let (out, input) = layer.base_shape();
                        if (out, input) != (3 * p.target.output, p.target.input) {
                            candle_gen::candle_core::bail!("bad fused QKV geometry at {path}");
                        }
                        b = b.pad_with_zeros(0, rows.start, out - rows.end)?;
                    }
                }
                layer
                    .push_peft_lora(a.t()?, b.t()?, f64::from(p.scale) * f64::from(spec.scale))
                    .map_err(|error| TensorError::Msg(error.to_string()))?;
                matched[index] = true;
            }
            Ok(())
        })
        .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        if let Some((p, _)) = projections
            .iter()
            .zip(matched)
            .find(|(_, matched)| !matched)
        {
            return Err(gen_core::Error::Msg(format!(
                "Ideogram 4.6 Dev LoRA target {} has no stage projection",
                p.target.path,
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core_family::ideogram_4_6::adapters::{
        resolve_targets, save_adapter, Factor, TrainingMode,
    };

    #[test]
    fn exported_dev_adapter_is_admitted_and_bound_to_the_native_projection() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("trained.safetensors");
        let targets = resolve_targets(&["final_layer.linear".into()]).unwrap();
        let target = &targets[0];
        save_adapter(&file, TrainingMode::Edit, 1, 0.25, &targets, |_, factor| {
            let shape = match factor {
                Factor::A => vec![1, target.input],
                Factor::B => vec![target.output, 1],
            };
            Ok((shape.clone(), vec![0; 4 * shape.iter().product::<usize>()]))
        })
        .unwrap();
        let spec = AdapterSpec::new(file, 0.5, AdapterKind::Lora);
        validate_adapters(std::slice::from_ref(&spec)).unwrap();
        let weight =
            Tensor::zeros((target.output, target.input), DType::BF16, &Device::Cpu).unwrap();
        let mut projection = QLinear::from_dense(
            candle_gen::candle_nn::Linear::new(weight, None),
            target.input,
            target.output,
        );
        install(
            &[spec],
            &Device::Cpu,
            |_| true,
            |visit| visit(&target.path, &mut projection),
        )
        .unwrap();
        assert_eq!(projection.adapters.len(), 1);
        assert_eq!(projection.adapters[0].default_scale(), 0.125);
    }
}
