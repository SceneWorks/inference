//! The real-weight check of SW-7389: a Qwen4 model whose lookup table is cut short while it
//! generates ends that request with [`Error::FileUnreadable`] naming the file, and the same process
//! then loads and serves another model.
//!
//! The run truncates the table files of the snapshot it is given, so that snapshot must be a copy the
//! run owns (a tier it prepared, or its local copy): never a shared Hub cache. Only files that hold
//! nothing but the table are cut, so the model's mapped weights stay whole.
//!
//! It also records the decode speed of a reply before the cut, beside what
//! [`run_table_failure`]'s caller measures with its own profile.

use core_llm::qwen4::is_table_tensor;
use core_llm::{
    Error, Message, Role, Sampling, StreamEvent, TextLlm, TextLlmOutput, TextLlmRequest,
    ThinkingMode,
};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Generated tokens after which the table is cut, so the cut lands in the middle of a reply.
pub const CUT_AFTER_TOKENS: usize = 8;

/// What a request asks for: enough text that the reply is still running when the table is cut.
const LONG_REPLY: &str = "Write the numbers from one to two hundred in words, one per line.";
const LONG_REPLY_TOKENS: u32 = 400;
/// A short request for the second model.
const SHORT_REPLY: &str = "In one sentence, what colour is the sky on a clear day?";
const SHORT_REPLY_TOKENS: u32 = 32;

/// The files of the snapshot `dir` that hold nothing but lookup-table tensors, from its index.
pub fn table_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let path = dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let index: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let map = index["weight_map"]
        .as_object()
        .ok_or_else(|| format!("{} has no weight_map", path.display()))?;
    let mut table = BTreeSet::new();
    let mut weights = BTreeSet::new();
    for (name, file) in map {
        let file = file
            .as_str()
            .ok_or_else(|| format!("{}: {name} names no file", path.display()))?;
        if is_table_tensor(name) {
            table.insert(file);
        } else {
            weights.insert(file);
        }
    }
    let files: Vec<PathBuf> = table
        .difference(&weights)
        .map(|file| dir.join(file))
        .collect();
    if files.is_empty() {
        return Err(format!(
            "{} has no file that holds only the lookup table",
            dir.display()
        ));
    }
    Ok(files)
}

fn request(prompt: &str, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        sampling: Sampling::greedy(),
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..TextLlmRequest::new(vec![Message::text(Role::User, prompt)], max_new_tokens)
    }
}

/// A reply's figures, or its error.
fn reply_json(reply: &Result<TextLlmOutput, Error>, seconds: f64) -> Value {
    match reply {
        Ok(output) => {
            let generated = output.usage.generated_tokens;
            let decode = output.timings.map(|t| t.decode.as_secs_f64());
            json!({
                "ok": true,
                "text": output.text,
                "generated_tokens": generated,
                "seconds": seconds,
                "decode_seconds": decode,
                // The first token is the prompt's.
                "decode_tok_s": decode
                    .filter(|d| *d > 0.0)
                    .map(|d| f64::from(generated.saturating_sub(1)) / d),
            })
        }
        Err(error) => json!({ "ok": false, "error": error.to_string(), "seconds": seconds }),
    }
}

/// Loads a model from a snapshot directory.
pub type Loader<'a> = dyn Fn(&Path) -> Result<Box<dyn TextLlm + 'a>, String> + 'a;

/// Load `snapshot` with `load`, reply once, then reply again and truncate its table files to nothing
/// after [`CUT_AFTER_TOKENS`] tokens; that reply must fail with [`Error::FileUnreadable`] naming one
/// of them. Drop the model, call `between` (to return a backend's cached memory), load `second` and
/// reply once. Writes what happened to `output` and fails unless every step did as it should.
pub fn run_table_failure<'a>(
    load: &Loader<'a>,
    between: &dyn Fn(),
    snapshot: &Path,
    second: &Path,
    output: &Path,
) -> Result<(), String> {
    let files = table_files(snapshot)?;
    let mut document = json!({
        "snapshot": snapshot,
        "table_files": files,
        "cut_after_tokens": CUT_AFTER_TOKENS,
        "second_model": second,
    });
    let mut failures = Vec::new();

    let started = Instant::now();
    let model = load(snapshot).map_err(|e| format!("load {}: {e}", snapshot.display()))?;
    document["load_seconds"] = json!(started.elapsed().as_secs_f64());

    let started = Instant::now();
    let before = model.generate(&request(LONG_REPLY, 96), &mut |_| ());
    document["before_cut"] = reply_json(&before, started.elapsed().as_secs_f64());
    if let Err(error) = &before {
        failures.push(format!("the reply before the cut failed: {error}"));
    }

    let cut: RefCell<Option<Result<(), String>>> = RefCell::new(None);
    let mut streamed = 0;
    let started = Instant::now();
    let reply = model.generate(&request(LONG_REPLY, LONG_REPLY_TOKENS), &mut |event| {
        if let StreamEvent::Token { .. } = event {
            streamed += 1;
            if streamed == CUT_AFTER_TOKENS {
                let truncated = files.iter().try_for_each(|file| {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(file)
                        .and_then(|handle| handle.set_len(0))
                        .map_err(|e| format!("truncate {}: {e}", file.display()))
                });
                *cut.borrow_mut() = Some(truncated);
            }
        }
    });
    let seconds = started.elapsed().as_secs_f64();
    let cut = cut.into_inner();
    document["cut"] = match &cut {
        None => json!({ "done": false }),
        Some(Ok(())) => json!({ "done": true }),
        Some(Err(error)) => json!({ "done": false, "error": error }),
    };
    document["streamed_tokens"] = json!(streamed);
    document["after_cut"] = reply_json(&reply, seconds);
    match (&cut, &reply) {
        (Some(Ok(())), Err(Error::FileUnreadable(unreadable))) => {
            document["after_cut"]["file_unreadable"] = json!({
                "path": unreadable.path,
                "kind": format!("{:?}", unreadable.kind),
                "reason": unreadable.reason,
            });
            if !files.contains(&unreadable.path) {
                failures.push(format!(
                    "the error names {}, which is not a truncated table file",
                    unreadable.path.display()
                ));
            }
        }
        (Some(Ok(())), Err(other)) => failures.push(format!(
            "the reply after the cut failed with another error: {other:?}"
        )),
        (Some(Ok(())), Ok(_)) => {
            failures.push("the reply after the cut succeeded; it read no row again".into())
        }
        (Some(Err(error)), _) => failures.push(error.clone()),
        (None, _) => failures.push(format!(
            "the reply ended after {streamed} tokens, before the cut"
        )),
    }

    drop(model);
    between();
    let started = Instant::now();
    match load(second) {
        Ok(other) => {
            document["second_load_seconds"] = json!(started.elapsed().as_secs_f64());
            let started = Instant::now();
            let reply = other.generate(&request(SHORT_REPLY, SHORT_REPLY_TOKENS), &mut |_| ());
            document["second_reply"] = reply_json(&reply, started.elapsed().as_secs_f64());
            match reply {
                Ok(output) if !output.text.trim().is_empty() => {}
                Ok(_) => failures.push("the second model replied with no text".into()),
                Err(error) => failures.push(format!("the second model's reply failed: {error}")),
            }
        }
        Err(error) => failures.push(format!("load {}: {error}", second.display())),
    }

    document["failures"] = json!(failures);
    document["passed"] = json!(failures.is_empty());
    let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
    std::fs::write(output, text + "\n").map_err(|e| format!("write {}: {e}", output.display()))?;
    println!("wrote {}", output.display());
    match failures.is_empty() {
        true => Ok(()),
        false => Err(failures.join("; ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::qwen4::{write_table, NgramHasher, NgramTable, Qwen4Moe, RowBlocks};
    use core_llm::{FinishReason, TextLlmDescriptor, Usage};

    fn testdata() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../llm/testdata/qwen4/tiny")
    }

    fn config() -> Qwen4Moe {
        let text = std::fs::read_to_string(testdata().join("config.json")).unwrap();
        Qwen4Moe::from_config(&serde_json::from_str(&text).unwrap())
            .unwrap()
            .unwrap()
    }

    /// A model that streams `x` up to its budget and, given a table, reads the table's rows for
    /// every token, as Qwen4 does.
    struct Stub {
        descriptor: TextLlmDescriptor,
        table: Option<(NgramHasher, NgramTable)>,
    }

    impl TextLlm for Stub {
        fn descriptor(&self) -> &TextLlmDescriptor {
            &self.descriptor
        }

        fn validate(&self, _: &TextLlmRequest) -> core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            request: &TextLlmRequest,
            on_event: &mut dyn FnMut(StreamEvent),
        ) -> core_llm::Result<TextLlmOutput> {
            let mut text = String::new();
            let tokens = request.max_new_tokens;
            for index in 0..tokens as usize {
                if let Some((hasher, table)) = &self.table {
                    let mut history = hasher.history_after(&[]);
                    table.read(&hasher.rows(&mut history, &[index as u32 + 5]))?;
                }
                text.push('x');
                on_event(StreamEvent::Token {
                    id: 1,
                    text: "x".into(),
                    index,
                    channel: core_llm::Channel::Content,
                });
            }
            Ok(TextLlmOutput {
                text,
                usage: Usage {
                    prompt_tokens: 1,
                    generated_tokens: tokens,
                },
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            })
        }
    }

    /// A snapshot whose table lies in files of its own, beside a weights file the run must not cut.
    fn snapshot() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let written = write_table(&testdata(), dir.path(), RowBlocks::Q8).unwrap();
        let mut map = serde_json::Map::new();
        for (name, file) in written.weight_map {
            map.insert(name, json!(file));
        }
        map.insert(
            "lm_head.weight".into(),
            json!("model-00001-of-00001.safetensors"),
        );
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            json!({ "weight_map": map }).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("model-00001-of-00001.safetensors"),
            "weights",
        )
        .unwrap();
        dir
    }

    #[test]
    fn only_files_that_hold_nothing_but_the_table_are_cut() {
        let dir = snapshot();
        let files = table_files(dir.path()).unwrap();
        assert!(!files.is_empty());
        assert!(files.iter().all(|file| file
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("ngram-table-")));
        let error = table_files(&testdata()).unwrap_err();
        assert!(error.contains("no file that holds only"), "{error}");
    }

    /// SW-7389: the run passes when the cut fails the reply with the typed error and another model
    /// then replies, and fails when the reply survives the cut.
    #[test]
    fn a_cut_table_fails_the_reply_and_another_model_replies() {
        let dir = snapshot();
        let out = tempfile::tempdir().unwrap();
        let record = out.path().join("table-failure.json");
        let between_called = std::cell::Cell::new(false);
        let load = |snapshot: PathBuf, reads: bool| {
            move |path: &Path| -> Result<Box<dyn TextLlm>, String> {
                let table = (reads && path == snapshot).then(|| {
                    let table = NgramTable::open(path, &config(), 0).unwrap();
                    (NgramHasher::new(&config(), 0), table)
                });
                Ok(Box::new(Stub {
                    descriptor: TextLlmDescriptor {
                        id: "stub".into(),
                        family: "qwen4".into(),
                        backend: "test".into(),
                        capabilities: Default::default(),
                    },
                    table,
                }))
            }
        };
        run_table_failure(
            &load(dir.path().to_owned(), true),
            &|| between_called.set(true),
            dir.path(),
            Path::new("/second"),
            &record,
        )
        .unwrap();
        assert!(between_called.get());
        let document: Value =
            serde_json::from_str(&std::fs::read_to_string(&record).unwrap()).unwrap();
        assert_eq!(document["passed"], true);
        assert_eq!(document["streamed_tokens"], CUT_AFTER_TOKENS);
        let named = document["after_cut"]["file_unreadable"]["path"]
            .as_str()
            .unwrap();
        assert!(named.contains("ngram-table-"), "{named}");
        assert_eq!(
            document["after_cut"]["file_unreadable"]["kind"],
            "UnexpectedEof"
        );
        assert_eq!(document["second_reply"]["ok"], true);

        // A model that never reads its table again replies whole: the run fails.
        let dir = snapshot();
        let error = run_table_failure(
            &load(dir.path().to_owned(), false),
            &|| (),
            dir.path(),
            Path::new("/second"),
            &record,
        )
        .unwrap_err();
        assert!(error.contains("succeeded"), "{error}");
    }
}
