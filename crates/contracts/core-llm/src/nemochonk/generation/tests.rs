use super::*;
use crate::nemochonk::tokenizer::{byte_tokenizer, SPECIAL_COUNT, TOOL_CALLS};
use crate::{Message, ToolCallCompletion};
use std::collections::VecDeque;

// One explicit choice per step. No tensors, device, checkpoint or learned operators.
struct Forced(VecDeque<u32>);
impl Forced {
    fn row(&mut self) -> Vec<f32> {
        let mut row = vec![-100.; SPECIAL_COUNT as usize + 256];
        row[self.0.pop_front().expect("extra decoder call") as usize] = 100.;
        row
    }
}

impl Session for Forced {
    fn prefill(&mut self, _: &Prompt, _: &TextLlmRequest) -> Result<Vec<f32>> {
        Ok(self.row())
    }
    fn advance(&mut self, _: u32, cancel: &CancelFlag) -> Result<Vec<f32>> {
        cancel.check()?;
        Ok(self.row())
    }
}

fn test_generator() -> Generator {
    let base = crate::TrainingBaseSpec::official_nemo_chonk_nano();
    Generator::new(
        byte_tokenizer(),
        "nano",
        "test",
        crate::ObservedBasePolicy {
            base_family: base.family,
            base_model_repo: base.repo_id,
            base_model_revision: base.revision,
            base_config_sha256: base.config_sha256,
            template: Some(crate::TemplateIdentity::official_nemo_chonk_nano()),
        },
    )
}

#[test]
fn traces_bind_the_loaded_base_and_reject_foreign_templates_before_prefill() {
    let mut req = request(1);
    let mut template = crate::TemplateIdentity::official_nemo_chonk_nano();
    req.policy_trace_context = Some(crate::PolicyTraceContext {
        policy_version: Some("base".into()),
        template: Some(template.clone()),
        ..Default::default()
    });
    let output = run(&req, &[EOS], &mut |_| {}).unwrap().output;
    let policy = output.policy_trace.unwrap().policy_identity.unwrap();
    assert_eq!(policy.template, template);
    assert_eq!(policy.policy_version, "base");
    assert_eq!(policy.base_model_revision, crate::nemochonk::REVISION);
    assert!(policy.adapter_digest.is_none());
    template.renderer_revision.push('0');
    req.policy_trace_context.as_mut().unwrap().template = Some(template);
    assert!(matches!(
        run(&req, &[], &mut |_| panic!("early event")),
        Err(Error::InvalidRequest(_))
    ));
}

fn run(
    req: &TextLlmRequest,
    ids: &[u32],
    events: &mut dyn FnMut(StreamEvent),
) -> Result<StrictTextLlmOutput> {
    let generator = test_generator();
    let prompt = generator.prompt(req)?;
    generator.generate(Forced(ids.to_vec().into()), prompt, req, events)
}

fn request(n: u32) -> TextLlmRequest {
    let mut req = TextLlmRequest::new(vec![Message::user("hello")], n);
    req.sampling.temperature = 0.;
    req.capture_policy_trace = true;
    req
}

#[test]
fn stop_spanning_draws_never_leaks_into_stream_or_changes_the_action_mask() {
    let mut req = request(45);
    req.stop = vec!["END".into()];
    let mut ids = vec![THINK];
    ids.extend(byte_tokenizer().encode("x").unwrap());
    ids.push(END_THINK);
    ids.extend(byte_tokenizer().encode("okEND").unwrap());
    let mut content = String::new();
    let mut done = 0;
    let out = run(&req, &ids, &mut |e| match e {
        StreamEvent::Token {
            text,
            channel: Channel::Content,
            ..
        } => content.push_str(&text),
        StreamEvent::Done { .. } => done += 1,
        _ => {}
    })
    .unwrap()
    .output;
    assert_eq!(out.text, "ok");
    assert_eq!(content, "ok");
    assert_eq!(out.thinking.as_deref(), Some("x"));
    assert_eq!(done, 1);
    let trace = out.policy_trace.unwrap();
    assert_eq!(trace.sampled_token_ids, ids);
    assert_eq!(trace.processed_logprobs, vec![0.; ids.len()]);
    assert_eq!(
        trace.action_mask,
        crate::build_action_mask(trace.prompt_token_ids.len(), ids.len())
    );
}

#[test]
fn reasoning_allow_mask_transitions_to_json_at_the_native_close_token() {
    let mut req = request(16);
    req.constraint = Some(crate::Constraint::Json);
    let mut ids = vec![THINK, SPECIAL_COUNT + b'x' as u32, END_THINK];
    ids.extend(byte_tokenizer().encode("{}").unwrap());
    ids.push(EOS);
    let out = run(&req, &ids, &mut |_| {}).unwrap().output;
    assert_eq!(out.text, "{}");
    assert_eq!(out.finish_reason, Some(FinishReason::Stop));
    assert_eq!(out.policy_trace.unwrap().sampled_token_ids, ids);
}

#[test]
fn incomplete_tool_group_and_cancel_do_not_execute_calls() {
    let req = request(1);
    let out = run(&req, &[TOOL_CALLS], &mut |_| {}).unwrap();
    assert!(out.output.tool_calls.is_empty());
    assert_eq!(out.tool_completion, ToolCallCompletion::Incomplete);
    let flag = req.cancel.clone();
    let mut events = vec![];
    let err = run(&req, &[SPECIAL_COUNT + b'x' as u32], &mut |event| {
        events.push(event);
        flag.cancel()
    })
    .unwrap_err();
    assert!(matches!(err, Error::Canceled));
    assert!(matches!(&events[..], [StreamEvent::Token { .. }]));
}

#[test]
fn malformed_tool_closure_drops_group_and_reports_terminal_usage() {
    let req = request(10);
    let mut terminal = None;
    let output = run(&req, &[TOOL_CALLS, EOS], &mut |event| {
        if let StreamEvent::Done { usage, .. } = event {
            terminal = Some(usage);
        }
    })
    .unwrap();
    assert_eq!(output.tool_completion, ToolCallCompletion::Incomplete);
    assert!(output.output.tool_calls.is_empty());
    assert_eq!(terminal, Some(output.output.usage));
    assert_eq!(output.output.usage.generated_tokens, 2);
}

#[test]
fn constrained_thought_cannot_open_tools_and_bypass_json() {
    let mut req = request(5);
    req.constraint = Some(crate::Constraint::Json);
    let ids = [
        THINK,
        TOOL_CALLS,
        SPECIAL_COUNT + b'{' as u32,
        SPECIAL_COUNT + b'}' as u32,
        EOS,
    ];
    let output = run(&req, &ids, &mut |_| {}).unwrap().output;
    assert_eq!(output.text, "{}");
    assert_eq!(output.policy_trace.unwrap().sampled_token_ids[1], END_THINK);
    req.stop = vec!["}".into()];
    let generator = test_generator();
    assert!(matches!(generator.prompt(&req), Err(Error::Unsupported(_))));
}

#[test]
fn broker_sees_exactly_one_event_per_policy_action_even_across_controls_and_held_back_stops() {
    let mut req = request(8);
    req.stop = vec!["abc".into()];
    let mut ids = vec![THINK, SPECIAL_COUNT + b'a' as u32, END_THINK];
    ids.extend(byte_tokenizer().encode("ab").unwrap());
    ids.push(EOS);
    let mut stream_ids = Vec::new();
    let mut text = String::new();
    let reply = run(&req, &ids, &mut |event| {
        if let StreamEvent::Token {
            id,
            index,
            channel,
            text: part,
        } = event
        {
            assert_eq!(index, stream_ids.len());
            stream_ids.push(id);
            if channel == Channel::Content {
                text.push_str(&part);
            }
        }
    })
    .unwrap()
    .output;
    assert_eq!(text, "ab");
    assert_eq!(reply.text, text);
    assert_eq!(stream_ids, reply.policy_trace.unwrap().sampled_token_ids);
    let decode = reply.decode.unwrap();
    assert_eq!(decode.sampler, "host:processed-logits");
    assert_eq!(decode.path, "reference");
}
