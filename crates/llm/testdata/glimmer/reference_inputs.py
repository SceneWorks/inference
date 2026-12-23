"""Rebuild the frozen inputs from the full pinned tokenizer, without learned computation.

uv run --no-project --with tokenizers==0.21.4 --with jinja2==3.1.6 python reference_inputs.py SNAPSHOT [--check]
"""
import argparse
import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from check_chat import pinned


HERE = Path(__file__).resolve().parent
DATE = "2026-09-02"
EFFORT = "low"


def case(name, ids, forced, media, inputs=None):
    return dict(name=name, inputs=inputs, input_ids=ids, forced_ids=forced,
                position_ids=list(range(len(ids) + len(forced))),
                media=media, current_date=DATE, reasoning_effort=EFFORT)


def generate(snapshot):
    geometry = json.loads((HERE / "geometry.json").read_bytes())
    publisher = geometry["publisher"]["bf16"]
    tokenizer = Tokenizer.from_str(pinned(snapshot / "tokenizer.json", publisher["sha256"]["tokenizer.json"]))
    template = pinned(snapshot / "chat_template.jinja",
                      "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    render = env.from_string(template.replace("{%- generation %}", "{#- generation #}")
                             .replace("{%- endgeneration %}", "{#- endgeneration #}")).render

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(name, messages, answer="OK", **options):
        inputs = dict(messages=messages, current_date=DATE, reasoning_effort=EFFORT,
                      add_generation_prompt=True, bos_token="<|begin_of_text|>", **options)
        ids = encode(render(**inputs))
        forced = encode(" to=user<|message|>" + answer + "<|eot|>")
        media = []
        if name in ("image", "video"):
            item = dict(geometry[name], kind=name, token_ranges=[])
            item.pop("test_timestamp_token_ids", None)
            is_video = name == "video"
            tag = "vid" if is_video else "image"
            marker = publisher["config"][name + "_token_id"]
            if ids.count(marker) != 1:
                raise ValueError("expected one media placeholder")
            offset = ids.index(marker)
            replacement = [tokenizer.token_to_id(f"<|{tag}_start|>")]
            for group, text in enumerate(item.get("group_timestamp_text", [""])):
                if group:
                    replacement.append(tokenizer.token_to_id("<|vid_frame_separator|>"))
                replacement.extend(encode(text))
                start = len(replacement) + offset
                replacement.extend([marker] * item["tokens_per_group"])
                item["token_ranges"].append([start, len(replacement) + offset])
            replacement.append(tokenizer.token_to_id(f"<|{tag}_end|>"))
            ids[offset:offset+1] = replacement
            media.append(item)
        return case(name, ids, forced, media, inputs)

    def user(content):
        return {"role": "user", "content": content}

    cases = [prompt("short", [user("Reply with OK.")])]
    for name, count in [("window", 220), ("long", 1700)]:
        # Different distant keys exercise attention beyond a local window.
        content = "".join(f"Record {i:04}: code {(31*i+19)%10000:04}.\n" for i in range(count))
        cases.append(prompt(name, [user(content + "Give the code for record 0000.")], "0019"))
    for kind in ["image", "video"]:
        cases.append(prompt(kind, [user([{"type": kind}, {"type": "text", "text": "Describe this."}])]))
    function = {"name": "lookup", "arguments": {"id": 7}}
    spec = {"name": "lookup", "description": "Look up a code.", "parameters": {
        "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}
    messages = [user("Look up record 7."),
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "type": "function", "function": function}]},
                {"role": "tool", "name": "lookup", "tool_call_id": "a", "content": "42"}]
    cases.append(prompt("tool", messages, "42", tools=[{"type": "function", "function": spec}]))
    schema = json.loads((HERE / "chat_oracle.json").read_bytes())["schema"]["inputs"]["response_format"]
    cases.append(prompt("schema", [user("Return value OK.")], '{"value":"OK"}', response_format=schema))
    if not 2048 < len(cases[1]["input_ids"]) < 4096 or not 16384 <= len(cases[2]["input_ids"]) <= 24576:
        raise ValueError("context probes do not straddle the required boundaries")

    tiny = []
    for item in cases:
        name = item["name"]
        if name not in {"short", "window", "image", "video"}:
            continue
        # Use non-reserved synthetic tokens, keeping media ranges exactly aligned.
        n = {"short": 9, "window": 2060}.get(name, len(item["input_ids"]))
        ids = [((i * 31 + i // 7) % 240) for i in range(n)]
        for medium in item["media"]:
            for start, end in medium["token_ranges"]:
                ids[start:end] = [254 if name == "image" else 255] * (end - start)
        tiny.append(case(name, ids, [12, 48, 91], item["media"]))
    return {"reference_inputs.json": cases, "reference_tiny_inputs.json": tiny}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for filename, rows in generate(args.snapshot).items():
        path = HERE / filename
        data = (json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if args.check:
            if data != path.read_bytes():
                raise ValueError(f"frozen inputs differ in {filename}")
        else:
            path.write_bytes(data)
        print(filename, hashlib.sha256(data).hexdigest(), {r["name"]: len(r["input_ids"]) for r in rows})
