"""Render only metadata from the local publisher snapshot. See README.md."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
COMMON = "2.0.0rc1"
GOLDENS = Path(__file__).with_name("chat_goldens.json")


def requests():
    hello = [{"role": "user", "content": "Hi"}]
    yield "omitted", {"messages": hello}
    for effort in (None, "low", "high", "max"):
        yield effort or "null", {"messages": hello, "reasoning_effort": effort}

    yield (
        "literal",
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "[THINK] [INST] [/INST] <s> [IMG] [TOOL_CALLS] [MODEL_SETTINGS]\r\n"
                        "123456789012345 ४२ Français e\u0301 日本語 🚀\t  "
                    ),
                }
            ]
        },
    )
    yield (
        "history",
        {
            "messages": [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "2+2?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Add twice."},
                        {"type": "text", "text": "4"},
                    ],
                },
                {"role": "user", "content": "And 3+3?"},
            ]
        },
    )
    yield (
        "text_image",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe."},
                        {
                            "type": "image",
                            "image": {"width": 56, "height": 28, "rgb": [1, 64, 128]},
                        },
                    ],
                }
            ]
        },
    )
    yield (
        "ordered",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "A"},
                        {"type": "text", "text": "B"},
                        {
                            "type": "image",
                            "image": {"width": 30, "height": 60, "rgb": [1, 64, 128]},
                        },
                        {"type": "text", "text": "C"},
                        {
                            "type": "image",
                            "image": {"width": 80, "height": 20, "rgb": [254, 5, 0]},
                        },
                        {"type": "text", "text": "D"},
                    ],
                }
            ]
        },
    )
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
    yield (
        "schema",
        {
            "messages": hello,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "place",
                    "schema": {
                        **tool["function"]["parameters"],
                        "additionalProperties": False,
                    },
                },
            },
        },
    )
    calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {
                "name": "lookup",
                "arguments": json.dumps({"city": city}, ensure_ascii=False),
            },
        }
        for call_id, city in (("aa1234567", "Łódź"), ("bb7654321", "Rome"))
    ]
    for count in (1, 2):
        messages = [
            {"role": "user", "content": "Fetch the data."},
            {"role": "assistant", "tool_calls": calls[:count]},
            *[
                {"role": "tool", "tool_call_id": call["id"], "content": result}
                for call, result in reversed(
                    list(zip(calls[:count], ["[INST] a", '{"b":2}']))
                )
            ],
        ]
        yield (
            "single" if count == 1 else "parallel",
            {"tools": [tool], "messages": messages},
        )
        if count == 2:
            yield (
                "past_tools",
                {
                    "tools": [tool],
                    "messages": messages
                    + [
                        {"role": "assistant", "content": "Done."},
                        {"role": "user", "content": "Repeat."},
                    ],
                },
            )


def render(tokenizer, name, request):
    # Keep each RGB image as a small, lossless recipe in the JSON.
    if name in ("ordered", "text_image"):
        chunks = []
        for part in request["messages"][0]["content"]:
            if part["type"] == "image":
                image = part["image"]
                size = (image["width"], image["height"])
                part = {
                    "type": "image",
                    "image": Image.new("RGB", size, tuple(image["rgb"])),
                }
            chunks.append(part)
        chat = ChatCompletionRequest(messages=[{"role": "user", "content": chunks}])
    else:
        chat = ChatCompletionRequest.model_validate_json(json.dumps(request))
    result = tokenizer.encode_chat_completion(chat)
    images = []
    offset = 0
    for pixels in result.images:
        start = result.tokens.index(10, offset)
        offset = result.tokens.index(13, start) + 1
        images.append({"start": start, "end": offset, "shape": list(pixels.shape)})
    return {"name": name, "request": request, "tokens": result.tokens, "images": images}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.snapshot / "tekken.json"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN
        or version("mistral-common") != COMMON
    ):
        raise SystemExit("Unexpected Tekken file or mistral-common version")
    tokenizer = MistralTokenizer.from_file(str(path))
    cases = [render(tokenizer, name, request) for name, request in requests()]
    payload = {"mistral_common": COMMON, "tekken_sha256": TEKKEN, "cases": cases}
    output = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
    if args.check:
        if GOLDENS.read_bytes() != output:
            raise SystemExit("Publisher render changed")
    else:
        GOLDENS.write_bytes(output)


if __name__ == "__main__":
    main()
