"""Where dev-host puts a job's temp folder.

dev-host before 0.2.0 keeps job folders in <root>/t; 0.2.0 and later keep them in the host's
own folder, <root>/hosts/<host>/t.
"""
from pathlib import Path


def is_job_parent(root: Path, parent: Path) -> bool:
    """True when `parent` is the t/ folder of either dev-host layout under `root`."""
    return parent.name == "t" and (parent.parent == root or parent.parent.parent == root / "hosts")
