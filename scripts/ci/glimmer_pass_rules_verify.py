#!/usr/bin/env python3
"""Verify one downloaded v3 pass rule campaign or rehearsal on any host (SW-7687). Runs no model.

Download both artifacts of the run, each into its own empty folder, check out the source commit of the campaign, then:

    GH_TOKEN=... python3 scripts/ci/glimmer_pass_rules_verify.py --main MAIN --rows ROWS --source SHA --run-id N --run-attempt N

Without --rows the units, limits, grades and verdict are recomputed from the published errors. With --rows the errors, the
arithmetic refusals and the old rule are recomputed too, for every output that has published rows. A draft also needs
--draft-snapshot, the folder of the original draft checkpoint, because the old rule reads its selector codebooks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci import glimmer_pass_rules_artifact as artifact, glimmer_pass_rules_reference as controller


def verify(main, coordinate, rows=None, draft_snapshot=None):
    bound = artifact.verify_directory(main.resolve(), coordinate)
    request, recomputed = bound["request"], None
    if rows is not None:
        plan = json.loads((main / "receipt.json").read_bytes())["plan"]
        if plan["draft"] is not None and draft_snapshot is None:
            raise ValueError("the old draft rule needs --draft-snapshot")
        with tempfile.TemporaryDirectory() as temporary:
            references, limits = controller.fetch_references(request, Path(temporary), coordinate["source_sha"])
            context = dict(v2=limits, adapter=plan["adapter"], draft_snapshot=draft_snapshot,
                           receipts={name: item[0] / "receipt.json" for name, item in references.items()})
            recomputed = artifact.verify_rows(bound, rows.resolve(), context)
    return dict(verified=True, rehearsal=bound["report"]["rehearsal"], valid_heads=bound["report"]["valid_heads"],
                outcome=bound["report"]["outcome"], recomputed_from_rows=recomputed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--run-attempt", required=True, type=int)
    parser.add_argument("--draft-snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.main, dict(source_sha=args.source, run_id=args.run_id, run_attempt=args.run_attempt),
                            args.rows, args.draft_snapshot), indent=2))
