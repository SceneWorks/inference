"""Dedicated manual Glimmer adapter native proof entry point and release replay."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_native as shared


def registry(root=ROOT):
    return shared.registry('adapter', root)


def fetch_verified_receipt(coordinate, out):
    return shared.fetch_verified_receipt('adapter', coordinate, out)


if __name__ == '__main__':
    shared.cli('adapter')
