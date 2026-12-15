"""Every shared ``Weights`` loader proof site must be registered in the reader catalogue.

``scripts/ci/model-input-readers.json`` is hand-maintained, while the loaders in candle-gen and
mlx-gen name their own proof site as a string literal. A loader added without a catalogue entry
still renders, but every explicit model proof that reaches it is then refused as "input receipt is
not a complete source-whitelisted successful reader/role" after the full render has run (SW-7517:
``from_files_filtered_host_packed`` went unregistered from its introduction). This check is pure
source parsing; it executes no model code.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOADER_SITE = re.compile(r'"((?:candle|mlx)-gen::Weights::[A-Za-z_][A-Za-z0-9_]*)"')


class ReaderCatalogueCoversLoaderProofSites(unittest.TestCase):
    def test_every_weights_loader_proof_site_is_a_model_weights_reader(self):
        catalogue = json.loads((ROOT / 'scripts/ci/model-input-readers.json').read_text(encoding='utf-8'))
        readers = catalogue['readers']
        sites = {}
        for source in (ROOT / 'crates').rglob('*.rs'):
            if 'target' in source.parts or 'vendor' in source.parts:
                continue
            for site in LOADER_SITE.findall(source.read_text(encoding='utf-8', errors='replace')):
                sites.setdefault(site, source.relative_to(ROOT).as_posix())
        self.assertTrue(sites, 'no Weights loader proof sites found; the source pattern is stale')
        missing = {site: path for site, path in sites.items() if site not in readers}
        self.assertEqual(missing, {}, 'register these loader proof sites in scripts/ci/model-input-readers.json')
        for site in sites:
            self.assertEqual(readers[site]['role'], 'model-weights', site)
            self.assertNotIn(site, catalogue.get('supporting_not_consumption', []), site)


if __name__ == '__main__':
    unittest.main()
