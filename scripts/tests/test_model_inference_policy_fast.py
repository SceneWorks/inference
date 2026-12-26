"""The fast policy route must report exactly what the unchanged policy script reports."""
import ast
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.ci import check_model_inference_policy_fast as fast

ROOT = Path(__file__).resolve().parents[2]
policy = fast.policy
SEALED = ROOT / 'scripts/check_model_inference_policy.py'
FAST = ROOT / 'scripts/ci/check_model_inference_policy_fast.py'
# The policy script that the replacements were compared with.
COMPARED = 'c6dbd89a5202da8b1fedc6ee790e3285ae6c51b3900881ce8bdd8a65fa7cf13f'

IGNORE = '#[ignore = "' + policy.CANONICAL + '"]'
CLEAN = ('#[test]\n' + IGNORE + '\nfn model_case() { model.forward(&x); '
         'println!("MODEL_INFERENCE_BODY_COMPLETED model_case"); }\n')
REGISTRY = [{
    'package': 'mlx-gen-example', 'target': 'lib', 'target_kind': 'lib', 'fqn': 'model_case',
    'cargo_target_metadata': {'name': 'lib', 'kind': ['lib'], 'crate_types': ['lib']},
    'source': 'crates/example/src/lib.rs', 'execution_role': 'direct', 'backend': 'cpu',
    'fixture_identity': 'synthetic', 'configuration_source': 'source', 'output_contract': 'assertions'}]
SOURCE = 'crates/example/src/lib.rs'
WORKFLOW = '.github/workflows/example.yml'


def push(command):
    return 'on: push\njobs:\n  job:\n    runs-on: x\n    steps:\n      - run: ' + command + '\n'


# name -> (files that differ from the clean tree, text the error must contain)
VIOLATIONS = {
    'tagged test is not registered': (
        {SOURCE: CLEAN + '#[test]\n' + IGNORE + '\nfn extra() {}\n'},
        'tagged model test is not registered: extra'),
    'untagged ignored test runs a learned seam': (
        {SOURCE: CLEAN + '#[test]\n#[ignore = "slow"]\nfn extra() { block.forward(&x); }\n'},
        'ignored test executes a learned-model seam'),
    'registered test runs as an ordinary test': (
        {SOURCE: CLEAN.replace(IGNORE + '\n', '')}, 'must be unconditionally ignored'),
    'registered test lost its completion marker': (
        {SOURCE: CLEAN.replace('MODEL_INFERENCE_BODY_COMPLETED', 'DONE')}, 'completion marker is missing'),
    'completion marker has no registry entry': (
        {SOURCE: CLEAN + '// MODEL_INFERENCE_BODY_COMPLETED other_case\n'}, 'no executable registry binding: other_case'),
    'baseline entry is stale': (
        {policy.UNTAGGED_IGNORE_BASELINE: json.dumps([{'source': SOURCE, 'test': 'gone'}])}, 'stale entry'),
    'runnable documentation runs a learned seam': (
        {SOURCE: CLEAN + '/// ```\n/// model.generate(&x);\n/// ```\nfn documented() {}\n'}, 'runnable Rustdoc executes'),
    'ordinary workflow overrides an ignore': (
        {WORKFLOW: push('cargo test -p core-llm -- --ignored')}, 'automatic push reaches model execution'),
    'ordinary workflow runs a model through an imported helper': (
        {WORKFLOW: push('python3 driver.py'), 'driver.py': 'import helper\nhelper.start("bench")\n',
         'helper.py': 'import subprocess\ndef start(name):\n    subprocess.run(["target/release/" + name])\n'},
        'driver.py -> helper.py -> line 3 -> native driver: target/release/bench'),
    'a .yaml workflow is checked too': (
        {'.github/workflows/other.yaml': push('mystery-tool --go')}, 'unresolved command: mystery-tool'),
    'ordinary workflow runs an unresolved command': (
        {WORKFLOW: push('mystery-tool --go')}, 'unresolved command: mystery-tool'),
    'profile all needs no confirmation': (
        {WORKFLOW: 'on:\n  workflow_dispatch:\n    inputs:\n      profile: {required: true, default: "", options: [all]}\njobs: {}\n'},
        'aggregate all requires'),
}


class FastPolicyRoute(unittest.TestCase):
    def tree(self, folder, changes=None):
        files = {SOURCE: CLEAN, WORKFLOW: push('echo ok'),
                 'scripts/ci/model-inference-proofs.json': json.dumps(REGISTRY), **(changes or {})}
        for name, text in files.items():
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        shutil.copyfile(ROOT / 'scripts/ci/model_inference_proofs.py', Path(folder) / 'scripts/ci/model_inference_proofs.py')

    def both(self, changes=None):
        with tempfile.TemporaryDirectory() as folder:
            self.tree(folder, changes)
            results = [subprocess.run([sys.executable, str(script), folder], capture_output=True,
                                      encoding='utf-8')
                       for script in (SEALED, FAST)]
        sealed, quick = [(result.returncode, result.stdout, result.stderr) for result in results]
        self.assertEqual(quick, sealed)
        return sealed

    def test_clean_tree_passes_on_both_routes(self):
        code, stdout, stderr = self.both()
        self.assertEqual((code, stderr), (0, ''))
        self.assertIn('routing OK', stdout)

    def test_each_violation_reports_the_same_errors_on_both_routes(self):
        for name, (changes, expected) in VIOLATIONS.items():
            with self.subTest(name):
                code, _, stderr = self.both(changes)
                self.assertEqual(code, 1)
                self.assertIn(expected, stderr)
                self.assertNotIn('Traceback', stderr)

    def test_errors_keep_the_workflow_order(self):
        names = ('b', 'a', 'c')
        _, _, stderr = self.both({f'.github/workflows/{name}.yml': push(f'tool-{name}') for name in names})
        self.assertEqual([line.split('.yml')[0] for line in stderr.splitlines()], sorted(names))

    def test_a_workflow_that_cannot_be_checked_fails_both_routes(self):
        for text in ('on: [push\n', ''):
            with self.subTest(text), tempfile.TemporaryDirectory() as folder:
                self.tree(folder, {WORKFLOW: text})
                for script in (SEALED, FAST):
                    result = subprocess.run([sys.executable, str(script), folder], capture_output=True, encoding='utf-8')
                    self.assertNotEqual(result.returncode, 0, script.name)
                    self.assertNotIn('routing OK', result.stdout)

    def test_the_policy_script_is_the_one_that_was_compared(self):
        digest = hashlib.sha256(SEALED.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        self.assertEqual(digest, COMPARED, 'The policy script changed. Carry the change into the replacements of '
                         'check_model_inference_policy_fast.py, compare both scripts on this checkout, then update COMPARED.')

    def test_ordinary_ci_may_run_the_fast_route(self):
        graph = policy.RunGraph(ROOT)
        graph.shell('python3 -I ' + FAST.relative_to(ROOT).as_posix(), ('ci.yml/workspace',))
        self.assertEqual({kind for kind, _ in graph.findings}, {'ordinary'}, graph.findings)

    def test_replacements_are_removed_after_a_run(self):
        before = (ast.parse, ast.walk, ast.iter_child_nodes, ast.unparse, policy.rust_mask, policy.matching_brace)
        with self.assertRaises(RuntimeError), fast.replaced():
            self.assertIsNot(ast.walk, before[1])
            raise RuntimeError
        self.assertEqual((ast.parse, ast.walk, ast.iter_child_nodes, ast.unparse,
                          policy.rust_mask, policy.matching_brace), before)


class RustReplacements(unittest.TestCase):
    def test_mask_is_identical_for_every_rust_file(self):
        folders = ('crates', 'ios-host', 'vendor', 'tests')
        sources = [path for folder in folders for path in (ROOT / folder).glob('**/*.rs')]
        self.assertTrue(sources)
        for path in sources:
            text = path.read_text(encoding='utf-8')
            if fast.rust_mask(text) != policy.rust_mask(text):  # assertEqual would print both files
                self.fail(f'{path.relative_to(ROOT)}: masks differ')

    def test_mask_and_braces_are_identical_for_awkward_fragments(self):
        # Every way a literal, comment, escape or raw string can start, nest, or be cut short.
        parts = ['//', '/*', '*/', '/', '*', '"', "'", '\\', '\n', '\r', '\u2028', '#', 'r', 'b', 'c', 'x', 'é', ' ', '{', '}',
                 'r"', 'r#"', '"#', 'br##"', '"##', "'a'", "'\\''", "'\\\n'", 'r' + '#' * 255 + '"', 'r' + '#' * 256 + '"']
        generator = random.Random(7607)
        cases = ['', *parts] + [''.join(generator.choices(parts, k=generator.randrange(2, 14))) for _ in range(40000)]
        for text in cases:
            mask = policy.rust_mask(text)
            self.assertEqual(fast.rust_mask(text), mask, repr(text))
            for opening in range(len(mask)):
                if mask[opening] == '{':
                    self.assertEqual(self.brace(fast.matching_brace, mask, opening),
                                     self.brace(policy.matching_brace, mask, opening), repr(text))

    @staticmethod
    def brace(function, mask, opening):
        try:
            return function(mask, opening)
        except ValueError as error:
            return str(error)


class SyntaxTreeReplacements(unittest.TestCase):
    def test_walks_children_and_text_match_the_standard_library(self):
        for path in (SEALED, FAST, Path(__file__), ROOT / 'scripts/ci/model_inference_proofs.py'):
            source = path.read_text(encoding='utf-8')
            trees = fast.SyntaxTrees()
            for appended in ('', 'entry(1, [None])', ''):  # the script's only change to a parsed tree
                module = trees.parse(source)
                if appended:
                    module.body.append(ast.parse(appended).body[0])
                self.assertSame(trees.walk(module), ast.walk(module))
                self.assertEqual(ast.unparse(module), trees.unparse(module))
            for node in ast.walk(module):
                self.assertSame(trees.iter_child_nodes(node), ast.iter_child_nodes(node))
                if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Call)):
                    self.assertSame(trees.walk(node), ast.walk(node))
                    self.assertEqual(trees.unparse(node), ast.unparse(node))

    def assertSame(self, left, right):
        self.assertEqual([id(node) for node in left], [id(node) for node in right])

    def test_tracing_leaves_the_shared_trees_unchanged(self):
        with fast.replaced() as trees:
            graph = policy.RunGraph(ROOT)
            graph.script('scripts/ci/check_model_inference_policy_fast.py', [], ('ci.yml/workspace',))
        self.assertGreater(len(trees.modules), 3)
        for source, module in trees.modules.items():
            self.assertEqual(ast.dump(module, include_attributes=True), ast.dump(ast.parse(source), include_attributes=True))


if __name__ == '__main__':
    unittest.main()
