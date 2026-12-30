"""Regenerate metadata-only publisher requests on a tokenizer-equipped host."""

import argparse
import base64
import json
import zlib
from importlib.metadata import version
from pathlib import Path

from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from scripts.ci.nemochonk_reference import DATA, digest, prompts


def freeze(snapshot):
    chat = json.loads((DATA / "chat_goldens.json").read_bytes())
    tokenizer_file = snapshot / "tekken.json"
    if (
        version("mistral-common") != chat["mistral_common"]
        or digest(tokenizer_file) != chat["tekken_sha256"]
    ):
        raise ValueError("Wrong tokenizer or publisher vocabulary")
    encoder = MistralTokenizer.from_file(str(tokenizer_file))
    cases = []
    for name, prompt in prompts(snapshot):
        images = []
        if "multi_modal_data" in prompt:
            (gold,) = [row for row in chat["cases"] if row["name"] == name]
            fixtures = iter(prompt["multi_modal_data"]["image"])
            chunks = [
                ImageChunk(image=next(fixtures)) if part["type"] == "image" else part
                for part in gold["request"]["messages"][0]["content"]
            ]
            rendered = encoder.encode_chat_completion(
                ChatCompletionRequest(messages=[{"role": "user", "content": chunks}])
            )
            if rendered.tokens != prompt["prompt_token_ids"] or len(
                rendered.images
            ) != len(gold["images"]):
                raise ValueError("Changed image ordering or spans")
            for image in rendered.images:
                compressed = zlib.compress(image.astype("<f4").tobytes(), level=9)
                images.append(
                    {
                        "shape": list(image.shape),
                        "pixels_zlib_base64": base64.b64encode(compressed).decode(
                            "ascii"
                        ),
                    }
                )
        cases.append(
            {"name": name, "ids": prompt["prompt_token_ids"], "images": images}
        )
    result = {
        "tekken_sha256": digest(tokenizer_file),
        "chat_sha256": digest(DATA / "chat_goldens.json"),
        "cases": cases,
    }
    return (json.dumps(result, separators=(",", ":")) + "\n").encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    dest = Path(__file__).with_name("inputs.json")
    encoded = freeze(args.snapshot)
    if args.check:
        if encoded != dest.read_bytes():
            raise SystemExit("Publisher inputs differ")
    else:
        dest.write_bytes(encoded)
