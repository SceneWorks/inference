"""Require the exact runtime and proof sources for native Glimmer replay."""
import re
import subprocess


# Release evidence may add proof coordinates without changing these inputs.
SOURCE_CLOSURE_PATHS = (
    "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo", "vendor", "crates",
    ".github", "scripts", "tests/fixtures", "release/glimmer-official-manifest.json",
    "release/glimmer-draft-manifest.json", "release/glimmer-supplemental-manifest.json",
)


def source_identity(source, root):
    """Bind the producing commit to the current runtime, guards, workflows and verifiers."""
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("Glimmer proof requires an exact source revision")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, "HEAD"], cwd=root, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", source, "HEAD", "--", *SOURCE_CLOSURE_PATHS],
                   cwd=root, check=True)
    tree = subprocess.check_output(["git", "rev-parse", f"{source}^{{tree}}"], cwd=root, text=True)
    return {"revision": source, "tree": tree.strip()}
