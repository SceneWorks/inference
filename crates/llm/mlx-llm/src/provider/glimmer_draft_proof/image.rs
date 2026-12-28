//! Explicit nonqualifying image comparison. Both arms use the same frozen
//! tokens, positions, prompt geometry and fresh KV. The second arm supplies
//! only the two independent projected rows in place of the native rows.
use super::*;
use crate::models::llama::glimmer_components as trace;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub(super) const POLICY: &str = "glimmer-adapter-native-mlx-nax-cv-validation-image-v1";
const POSITIONS: [usize; 3] = [150, 151, 158];
const N: usize = 159;
thread_local! { static ACTIVE:RefCell<Option<PathBuf>>=const {RefCell::new(None)}; }

fn new(path: &Path) -> File {
    File::create_new(path).unwrap()
}
fn save(path: &Path, data: &[f32]) {
    let mut file = BufWriter::new(new(path));
    for x in data {
        assert!(x.is_finite());
        file.write_all(&x.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
}

pub(super) fn peft(target: &str, plane: &str, data: &Array) {
    ACTIVE.with_borrow(|active| {
        let Some(arm) = active else { return };
        let flat = data.reshape(&[-1, *data.shape().last().unwrap()]).unwrap();
        if flat.shape()[0] == 1 {
            return;
        } // the five forced decode rows
        assert_eq!(flat.shape()[0], N as i32);
        assert!(!target.contains(['/', '\\']));
        assert!(matches!(plane, "input" | "base" | "residual" | "adapted"));
        assert_eq!(
            flat.dtype(),
            if plane == "residual" {
                Dtype::Float32
            } else {
                Dtype::Bfloat16
            }
        );
        for pos in POSITIONS {
            let row = flat.take_axis(Array::from_int(pos as i32), 0).unwrap();
            save(
                &arm.join(pos.to_string())
                    .join(format!("witness.{target}.{plane}.f32le")),
                &to_f32_host(&row).unwrap(),
            );
        }
    });
}

pub(in crate::provider) fn projection(root: &Path, file: &str, width: usize) -> Array {
    let path = root.join(file);
    let bytes = width * 2 * 4;
    assert_eq!(fs::symlink_metadata(&path).unwrap().len(), bytes as u64);
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len(), bytes);
    let values: Vec<_> = raw
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let features = Array::from_slice(&values, &[2, width as i32])
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
    assert_eq!(to_f32_host(&features).unwrap(), values);
    features
}

pub(in crate::provider) fn swap(
    model: &CausalLm,
    ids: &[i32],
    x: &Array,
    teacher: &Array,
    output: &Path,
) -> Array {
    assert_eq!(ids.len(), N);
    assert_eq!(x.shape()[1], N as i32);
    let h = x.shape()[2] as usize;
    let y = model
        .splice_vision_features(x, ids, teacher, &[ids[150]])
        .unwrap();
    let mut expected = to_f32_host(x).unwrap();
    expected[150 * h..152 * h].copy_from_slice(&to_f32_host(teacher).unwrap());
    let actual = to_f32_host(&y).unwrap();
    assert_eq!(actual, expected);
    save(
        &output.join(format!("teacher.{h}.f32le")),
        &actual[150 * h..152 * h],
    );
    y
}

pub(super) fn tiny(proof: &NativeProof) {
    let root = proof.bf16_reference_path.join("tiny");
    let output = proof.output_dir();
    super::super::glimmer_proof::visit_small(&root, |model, runtime, case, prompt| {
        if case.name != "image" {
            return;
        }
        let ids: Vec<_> = prompt.ids.iter().map(|&n| n as i32).collect();
        let ranges: Vec<_> = prompt
            .media
            .iter()
            .map(|m| [m.tokens.start, m.tokens.end])
            .collect();
        assert_eq!(ranges, [[150, 152]]);
        let teacher = projection(&root, "image.projection.bf16.f32le", 96);
        for arm in ["native", "teacher"] {
            let mut cache = model.new_cache();
            let logits = if arm == "native" {
                runtime
                    .prefill_with(model, &mut cache, &ids, &prompt.media, 0, |p| {
                        save(&output.join("tiny.projection.f32le"), &to_f32_host(p)?);
                        Ok(())
                    })
                    .unwrap()
            } else {
                let x = model.embed_input_ids(&input_ids(&ids)).unwrap();
                let x = swap(model, &ids, &x, &teacher, output);
                model.decode_logits_from_embeds(&x, &mut cache, 0).unwrap()
            };
            let mut rows = to_f32_host(&logits).unwrap();
            let mut positions: Vec<_> = (0..N as u32).collect();
            for &id in &case.forced_ids {
                let pos = cache.offset();
                positions.push(pos as u32);
                let logits = model
                    .decode_logits(&input_ids(&[id as i32]), &mut cache, pos)
                    .unwrap();
                rows.extend(to_f32_host(&logits).unwrap());
            }
            case.verify_inputs(&prompt.ids, &positions, &ranges)
                .unwrap();
            assert_eq!(cache.offset(), 162);
            assert_eq!(rows.len(), 4 * 256);
            save(&output.join(format!("tiny.{arm}.f32le")), &rows);
        }
    });
}

struct Arm<'a> {
    path: PathBuf,
    teacher: Option<&'a Array>,
    output: &'a Path,
}
impl packed::TargetProof for Arm<'_> {
    fn inputs(&self, case: &reference::Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        assert_eq!(media, [[150, 152]]);
        case.verify_inputs(ids, positions, media).unwrap();
    }
    fn diagnostic_projection(&self, model: &CausalLm, ids: &[i32], fused: &Array) -> Option<Array> {
        self.teacher
            .map(|p| swap(model, ids, fused, p, self.output))
    }
    fn row(&self, _: &reference::Case, key: &str, values: &[f32]) {
        if matches!(key, "tap1" | "tap13" | "tap25" | "projection") {
            save(&self.path.join(format!("{key}.f32le")), values);
        }
    }
}
pub(super) fn run(
    proof: &NativeProof,
    provider: &LlamaProvider,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
) {
    let case = proof.reference.case("image").unwrap();
    let input = case.request().unwrap();
    let teacher = projection(
        proof.adapter_reference_path.as_ref().unwrap(),
        "image.projection.primary.f32le",
        g::HIDDEN_SIZE,
    );
    for (name, features) in [("native", None), ("teacher", Some(&teacher))] {
        let (_, prompt) = glimmer::render(&input, &provider.tokenizer).unwrap();
        let path = proof.output_dir().join(name);
        fs::create_dir(&path).unwrap();
        for pos in POSITIONS {
            fs::create_dir(path.join(pos.to_string())).unwrap();
        }
        let arm = Arm {
            path,
            teacher: features,
            output: proof.output_dir(),
        };
        let before = runtime.staged_loads.get();
        assert!(ACTIVE.replace(Some(arm.path.clone())).is_none());
        let (observed, adds) =
            trace::capture_image(|| packed::observe(&arm, case, model, runtime, prompt));
        assert_eq!(ACTIVE.take().unwrap(), arm.path);
        assert_eq!(runtime.staged_loads.get(), before + 1);
        new(&arm.path.join("residuals.f32le"))
            .write_all(&adds)
            .unwrap();
        serde_json::to_writer(new(&arm.path.join("components.json")), &observed).unwrap();
        mlx_rs::memory::clear_cache();
    }
}
pub(super) fn finish(proof: &NativeProof, runtime: &Value) {
    serde_json::to_writer(new(&proof.output_dir().join("runtime.json")), runtime).unwrap();
}
