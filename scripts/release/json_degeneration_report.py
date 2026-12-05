#!/usr/bin/env python3
"""Per-sample JSON validity of a `run_conversations` record (SW-F394 JSON degeneration experiment).

    python3 scripts/release/json_degeneration_report.py <record.json> [...]

For every reply: whether its text parses as JSON (a reply in a ```json fence is also tried without
the fence), its generated tokens, finish reason and proposer, and the first 300 characters after its
last complete top-level member. Then the share of valid replies per arm (the conversation id up to
`-seed`).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parses(text: str) -> bool:
    for candidate in (text, *(m.group(1) for m in [FENCE.match(text)] if m)):
        try:
            json.loads(candidate)
            return True
        except json.JSONDecodeError:
            pass
    return False


def after_last_member(text: str, width: int = 300) -> str:
    """The text after the last comma that ends a member of the outermost object or array."""
    depth, in_string, escaped, cut = 0, False, False, 0
    for index, char in enumerate(text):
        if in_string:
            escaped, in_string = (False, True) if escaped else (char == "\\", char != '"')
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        elif char == "," and depth == 1:
            cut = index + 1
    return text[cut:cut + width]


def main(paths: list[str]) -> int:
    arms: dict[str, list[bool]] = defaultdict(list)
    print("| sample | valid JSON | generated | finish | proposer | after the last complete member |")
    print("|---|---|---|---|---|---|")
    for path in paths:
        for conversation in json.loads(Path(path).read_text(encoding="utf-8"))["conversations"]:
            arm = conversation["id"].rsplit("-seed", 1)[0]
            if conversation["error"] or not conversation["replies"]:
                arms[arm].append(False)
                print(f"| {conversation['id']} | error | | | | {conversation['error']} |")
                continue
            reply = conversation["replies"][-1]
            valid = parses(reply["text"])
            arms[arm].append(valid)
            tail = json.dumps(after_last_member(reply["text"]), ensure_ascii=False).replace("|", "\\|")
            print(f"| {conversation['id']} | {valid} | {reply['sample']['generated_tokens']} | "
                  f"{reply['finish_reason']} | {(reply['decode'] or {}).get('proposer')} | {tail} |")
    print()
    for arm, valid in arms.items():
        print(f"{arm}: {sum(valid)}/{len(valid)} valid JSON")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
