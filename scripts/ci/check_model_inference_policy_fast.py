#!/usr/bin/env python3
"""Run scripts/check_model_inference_policy.py unchanged, with its slow pure functions replaced.

The bytes of that script are hashed by the Glimmer reference campaigns, so it cannot be edited to
make it faster. It spends almost all its time in two places: it traces imported Python modules once
per call site and walks each whole syntax tree about twenty times per trace, and it scans Rust
sources one character at a time. This entry point swaps in equivalents that return the same values
and then calls the script's own main(), which checks the workflows in a few processes. Every rule,
message and exit code still comes from there; run that script directly for the slow reference result.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import contextlib
import functools
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import check_model_inference_policy as policy

WORKERS = min(6, os.cpu_count() or 1)
sealed_check = policy.check
sealed_workflow_errors = policy.workflow_errors
trees = None  # one worker's syntax trees, kept from one workflow to the next

# What rust_mask blanks, tried in its order at each offset. Nested block comments and raw strings
# only match their opening here; their end is found below.
LITERAL = re.compile(r'''//[^\n]*|(?P<block>/\*)|(?:b|c)?r(?P<hashes>\#{0,255})"'''
                     r'''|"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\\Z)?|'(?:\\[^\n]|[^'\\\n])\'''', re.S)
BLOCK_EDGE = re.compile(r'/\*|\*/')
BRACE = re.compile(r'[{}]')


@functools.lru_cache(maxsize=256)
def rust_mask(text: str) -> str:
    pieces = []
    index = 0
    while match := LITERAL.search(text, index):
        start, end = match.span()
        if match['block']:
            depth = 1
            while depth:
                edge = BLOCK_EDGE.search(text, end)
                if edge is None:
                    end = len(text)
                    break
                depth += 1 if edge[0] == '/*' else -1
                end = edge.end()
        elif match['hashes'] is not None:
            close = '"' + match['hashes']
            found = text.find(close, end)
            end = len(text) if found < 0 else found + len(close)
        pieces.append(text[index:start])
        pieces.append('\n'.join(' ' * len(line) for line in text[start:end].split('\n')))
        index = end
    pieces.append(text[index:])
    return ''.join(pieces)


def matching_brace(mask: str, opening: int) -> int:
    depth = 1
    for brace in BRACE.finditer(mask, opening + 1):
        depth += 1 if brace[0] == '{' else -1
        if not depth:
            return brace.end()
    raise ValueError('unbalanced Rust function body')


class SyntaxTrees:
    """`ast` lookups that remember the answers for trees this object parsed.

    The policy script changes a parsed tree in one way only: it appends a call to Module.body. So
    parse() returns a new Module over shared statements, and walk() adds the appended statements.
    Any node that did not come from parse() goes to the standard library.
    """

    def __init__(self):
        self.real = {name: getattr(ast, name) for name in ('parse', 'walk', 'iter_child_nodes', 'unparse')}
        self.modules = {}   # source text -> the pristine Module
        self.children = {}  # id(node) -> its child nodes; the pristine Modules keep the ids valid
        self.levels = {}    # id(node) -> its descendants, one tuple for each depth
        self.texts = {}     # id(node) -> unparsed text

    def parse(self, source, *args, **kwargs):
        if args or kwargs or not isinstance(source, str):
            return self.real['parse'](source, *args, **kwargs)
        pristine = self.modules.get(source)
        if pristine is None:
            pristine = self.modules[source] = self.real['parse'](source)
            for node in self.real['walk'](pristine):
                self.children[id(node)] = tuple(self.real['iter_child_nodes'](node))
        module = ast.Module(body=list(pristine.body), type_ignores=list(pristine.type_ignores))
        module.pristine = pristine
        return module

    def iter_child_nodes(self, node):
        known = self.children.get(id(node))
        return self.real['iter_child_nodes'](node) if known is None else iter(known)

    def descendants(self, node):
        known = self.levels.get(id(node))
        if known is None:
            known = []
            level = self.children[id(node)]
            while level:
                known.append(level)
                level = tuple(child for parent in level for child in self.children[id(parent)])
            self.levels[id(node)] = known = tuple(known)
        return known

    def walk(self, node):
        if id(node) in self.children:
            nodes = [node]
            for level in self.descendants(node):
                nodes.extend(level)
            return iter(nodes)
        pristine = getattr(node, 'pristine', None)
        count = len(pristine.body) if pristine is not None else 0
        # Appended statements come last in the breadth-first order of every depth.
        if (pristine is None or node.type_ignores or len(node.body) < count
                or any(a is not b for a, b in zip(node.body, pristine.body))):
            return self.real['walk'](node)
        nodes = [node]
        added = node.body[count:]
        for level in self.descendants(pristine):
            nodes.extend(level)
            nodes.extend(added)
            added = [child for parent in added for child in self.iter_child_nodes(parent)]
        while added:
            nodes.extend(added)
            added = [child for parent in added for child in self.iter_child_nodes(parent)]
        return iter(nodes)

    def unparse(self, node):
        if id(node) not in self.children:
            return self.real['unparse'](node)
        known = self.texts.get(id(node))
        if known is None:
            known = self.texts[id(node)] = self.real['unparse'](node)
        return known


@contextlib.contextmanager
def replaced(remembered=None):
    """Install the equivalents for the duration of one run, optionally over trees already parsed."""
    remembered = remembered or SyntaxTrees()
    changes = [(ast, name, getattr(remembered, name)) for name in remembered.real]
    changes += [(policy, 'rust_mask', rust_mask), (policy, 'matching_brace', matching_brace)]
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in changes]
    try:
        for owner, name, equivalent in changes:
            setattr(owner, name, equivalent)
        yield remembered
    finally:
        for owner, name, original in before:
            setattr(owner, name, original)


def one_workflow(path: Path, root: Path) -> list[str]:
    """What check() computes for one workflow file, in a worker process."""
    import yaml
    global trees
    with replaced(trees) as trees:
        return sealed_workflow_errors(yaml.safe_load(path.read_text(encoding='utf-8')), path.name, root)


def check(root: Path) -> list[str]:
    """The script's own check(), collecting each workflow's errors from the worker that found them.

    check() asks for the workflows by name, one after another, so the order of the errors holds.
    """
    with ProcessPoolExecutor(WORKERS) as pool, replaced():
        started = {path.name: pool.submit(one_workflow, path, root)
                   for path in sorted((root / '.github/workflows').glob('*.y*ml'))}
        policy.workflow_errors = lambda workflow, name, root: started[name].result()
        try:
            return sealed_check(root)
        finally:
            policy.workflow_errors = sealed_workflow_errors


def main() -> int:
    policy.check = check
    try:
        return policy.main()
    finally:
        policy.check = sealed_check


if __name__ == '__main__':
    raise SystemExit(main())
