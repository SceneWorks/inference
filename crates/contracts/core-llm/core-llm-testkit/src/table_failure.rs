//! The real-weight check of SW-7389: a Qwen4 model whose lookup table is removed, or cut short,
//! while it generates ends that request with [`Error::FileUnreadable`] naming the file, and the same
//! process then loads and serves another model.
//!
//! One loaded model takes both breaks in turn. First the table files are removed mid-reply (their
//! bytes are kept under another name and put back afterwards, and a short reply then shows the
//! model reads its table again); then they are truncated to nothing mid-reply. The run changes the
//! table files of the snapshot it is given, so that snapshot must be a copy the run owns (a tier it
//! prepared, or its local copy): never a shared Hub cache. Only files that hold nothing but the
//! table are touched, so the model's mapped weights stay whole.
//!
//! It also records the decode speed of a reply before the breaks, beside what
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

/// How the table is broken mid-reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Break {
    /// Each file leaves its path; its bytes are kept under [`KEPT_SUFFIX`].
    Remove,
    /// Each file is cut to nothing.
    Truncate,
}

/// Where a removed table file's bytes wait to be put back.
const KEPT_SUFFIX: &str = "sw7389-kept";

fn kept(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".");
    name.push(KEPT_SUFFIX);
    PathBuf::from(name)
}

impl Break {
    fn name(self) -> &'static str {
        match self {
            Break::Remove => "remove",
            Break::Truncate => "truncate",
        }
    }

    /// The error kind the failed reply must carry.
    fn kind(self) -> std::io::ErrorKind {
        match self {
            Break::Remove => std::io::ErrorKind::NotFound,
            Break::Truncate => std::io::ErrorKind::UnexpectedEof,
        }
    }

    /// Break `file`. A removal keeps the bytes by a hard link (or, where the file system has
    /// none, a rename), so the path no longer names the file either way.
    fn apply(self, file: &Path) -> Result<(), String> {
        let failed = |what: &str, e: std::io::Error| format!("{what} {}: {e}", file.display());
        match self {
            Break::Remove => match std::fs::hard_link(file, kept(file)) {
                Ok(()) => std::fs::remove_file(file).map_err(|e| failed("remove", e)),
                Err(_) => std::fs::rename(file, kept(file)).map_err(|e| failed("move away", e)),
            },
            Break::Truncate => std::fs::OpenOptions::new()
                .write(true)
                .open(file)
                .and_then(|handle| handle.set_len(0))
                .map_err(|e| failed("truncate", e)),
        }
    }
}

/// Reply at length and break every table file after [`CUT_AFTER_TOKENS`] tokens. The reply must
/// fail before it ends with [`Error::FileUnreadable`] of the break's kind, naming one of `files`; a
/// removal may let a few tokens through first (`tokens_after_break`). Returns the
/// record and pushes what went wrong to `failures`.
fn break_mid_reply(
    model: &dyn TextLlm,
    files: &[PathBuf],
    how: Break,
    failures: &mut Vec<String>,
) -> Value {
    let cut: RefCell<Option<Result<(), String>>> = RefCell::new(None);
    let mut streamed = 0;
    let started = Instant::now();
    let reply = model.generate(&request(LONG_REPLY, LONG_REPLY_TOKENS), &mut |event| {
        if let StreamEvent::Token { .. } = event {
            streamed += 1;
            if streamed == CUT_AFTER_TOKENS {
                *cut.borrow_mut() = Some(files.iter().try_for_each(|file| how.apply(file)));
            }
        }
    });
    let seconds = started.elapsed().as_secs_f64();
    let cut = cut.into_inner();
    let mut record = json!({
        "break": how.name(),
        "done": cut == Some(Ok(())),
        "streamed_tokens": streamed,
        // A removal is caught by the first read after the table's check window (100 ms), so the
        // reply may stream a few tokens past the break; it must still fail before it ends.
        "tokens_after_break": streamed.saturating_sub(CUT_AFTER_TOKENS),
        "reply": reply_json(&reply, seconds),
    });
    if let Some(Err(error)) = &cut {
        record["error"] = json!(error);
    }
    let what = how.name();
    match (&cut, &reply) {
        (Some(Ok(())), Err(Error::FileUnreadable(unreadable))) => {
            record["reply"]["file_unreadable"] = json!({
                "path": unreadable.path,
                "kind": format!("{:?}", unreadable.kind),
                "reason": unreadable.reason,
            });
            if !files.contains(&unreadable.path) {
                failures.push(format!(
                    "{what}: the error names {}, which is not a table file",
                    unreadable.path.display()
                ));
            }
            if unreadable.kind != how.kind() {
                failures.push(format!(
                    "{what}: the error is of kind {:?}, not {:?}",
                    unreadable.kind,
                    how.kind()
                ));
            }
        }
        (Some(Ok(())), Err(other)) => failures.push(format!(
            "{what}: the reply failed with another error: {other:?}"
        )),
        (Some(Ok(())), Ok(_)) => {
            failures.push(format!("{what}: the reply succeeded; it read no row again"))
        }
        (Some(Err(error)), _) => failures.push(error.clone()),
        (None, _) => failures.push(format!(
            "{what}: the reply ended after {streamed} tokens, before the break"
        )),
    }
    record
}

/// Put every removed table file back under its own name.
fn put_back(files: &[PathBuf]) -> Result<(), String> {
    files.iter().try_for_each(|file| {
        std::fs::rename(kept(file), file).map_err(|e| format!("put back {}: {e}", file.display()))
    })
}

/// Load `snapshot` with `load` and reply once. Then reply again and remove its table files after
/// [`CUT_AFTER_TOKENS`] tokens; put them back and reply briefly, which must succeed; reply again and
/// truncate them to nothing after as many tokens. Each broken reply must fail with
/// [`Error::FileUnreadable`] naming one of them. Drop the model, call `between` (to return a
/// backend's cached memory), load `second` and reply once. Writes what happened to `output` and fails
/// unless every step did as it should.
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
        failures.push(format!("the reply before the breaks failed: {error}"));
    }

    let mut breaks = vec![break_mid_reply(
        &*model,
        &files,
        Break::Remove,
        &mut failures,
    )];
    match put_back(&files) {
        Ok(()) => {
            let started = Instant::now();
            let reply = model.generate(&request(SHORT_REPLY, SHORT_REPLY_TOKENS), &mut |_| ());
            document["after_put_back"] = reply_json(&reply, started.elapsed().as_secs_f64());
            if let Err(error) = reply {
                failures.push(format!(
                    "the reply after the table was put back failed: {error}"
                ));
            }
            breaks.push(break_mid_reply(
                &*model,
                &files,
                Break::Truncate,
                &mut failures,
            ));
        }
        Err(error) => failures.push(error),
    }
    document["breaks"] = json!(breaks);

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
                    // About a step's time, so the table's check window ends within the reply.
                    std::thread::sleep(std::time::Duration::from_millis(1));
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

    /// SW-7389: the run passes when removing and then truncating the table each fail the reply
    /// with the typed error, the model replies between them, and another model then replies; it
    /// fails when a reply survives a break.
    #[test]
    fn a_removed_or_cut_table_fails_the_reply_and_another_model_replies() {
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
        assert_eq!(document["passed"], true, "{document:#}");
        let breaks = document["breaks"].as_array().unwrap();
        assert_eq!(breaks.len(), 2);
        for (record, (name, kind)) in breaks
            .iter()
            .zip([("remove", "NotFound"), ("truncate", "UnexpectedEof")])
        {
            assert_eq!(record["break"], name);
            assert_eq!(record["done"], true);
            let streamed = record["streamed_tokens"].as_u64().unwrap() as usize;
            assert!(
                (CUT_AFTER_TOKENS..LONG_REPLY_TOKENS as usize).contains(&streamed),
                "{record}"
            );
            assert_eq!(record["tokens_after_break"], streamed - CUT_AFTER_TOKENS);
            let unreadable = &record["reply"]["file_unreadable"];
            assert!(
                unreadable["path"]
                    .as_str()
                    .unwrap()
                    .contains("ngram-table-"),
                "{unreadable}"
            );
            assert_eq!(unreadable["kind"], kind);
        }
        assert!(breaks[0]["reply"]["file_unreadable"]["reason"]
            .as_str()
            .unwrap()
            .contains("removed"));
        assert_eq!(document["after_put_back"]["ok"], true);
        assert_eq!(document["second_reply"]["ok"], true);
        // Every file is back under its own name, cut to nothing; no kept copy is left.
        for file in table_files(dir.path()).unwrap() {
            assert_eq!(std::fs::metadata(&file).unwrap().len(), 0);
            assert!(!kept(&file).exists());
        }

        // A model that never reads its table again replies whole: the run fails at both breaks.
        let dir = snapshot();
        let error = run_table_failure(
            &load(dir.path().to_owned(), false),
            &|| (),
            dir.path(),
            Path::new("/second"),
            &record,
        )
        .unwrap_err();
        assert!(
            error.contains("remove: the reply succeeded")
                && error.contains("truncate: the reply succeeded"),
            "{error}"
        );
    }
}
