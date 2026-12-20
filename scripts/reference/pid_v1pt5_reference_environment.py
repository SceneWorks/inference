"""Validate the hashed Python requirements for the PiD v1.5 CPU oracle."""
from importlib.metadata import version
from pathlib import Path
import sys

REQUIREMENTS = Path(__file__).with_name('pid_v1pt5_requirements-oracles.in')


def reference_packages():
    return dict(line.split('==', 1) for line in REQUIREMENTS.read_text(encoding='utf-8').splitlines() if line.strip() and not line.startswith('#'))


def validate_reference_environment():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('PiD reference requires Python 3.12')
    expected = reference_packages()
    actual = {name: version(name) for name in expected}
    if actual != expected:
        raise RuntimeError(f'PiD reference package versions differ: {actual}')
    return actual
