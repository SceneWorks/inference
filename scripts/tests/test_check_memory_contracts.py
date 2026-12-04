"""Self-tests and negative controls for `scripts/check_memory_contracts.py`
(SW-7013 / ENG-13 / MEM-1 / MEM-2 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_memory_contracts.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_memory_contracts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


VALID_CANONICAL_FILES = {
    guard.CANONICAL_MEMORY_DERIVE: (
        "pub fn derive_memory_contract() {}\n"
        "pub fn derive_memory_contract_with_overrides() {}\n"
        "pub fn derive_memory_contract_surfaces() {}\n"
    ),
    guard.CANONICAL_REGISTRY_PROVIDERS: (
        "impl ProviderRegistry {\n"
        "    pub fn memory_contract_surfaces(&self) {\n"
        "        let r = self.route_record(\"x\").unwrap();\n"
        "        let _ = r.derive_memory_contract();\n"
        "    }\n"
        "}\n"
    ),
}


class MemoryContractsGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertTrue((guard.ROOT / guard.CANONICAL_MEMORY_DERIVE).is_file())
        self.assertEqual(guard.check(), [])

    def test_legacy_fixture_resolver_and_resident_only_apis_are_rejected(self) -> None:
        cases = (
            ("crates/contracts/gen-core/src/x.rs", "pub struct MemoryContractFixtureRegistration;\n"),
            ("crates/contracts/gen-core/src/x.rs", "pub struct MemoryContractSurfaceResolverRegistration;\n"),
            ("crates/contracts/gen-core/src/x.rs", "pub struct ResidentOnlyMemoryContractRegistration;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "fn reg(b: B) { b.register_memory_contract_fixture(x); }\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn reg(b: B) { b.register_resident_only_memory_contract(x); }\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "fn rt(r: R) { r.with_memory_fixture(a, b); }\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn rt(r: R) { r.with_memory_surface_resolver(a); }\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn rt(r: R) { r.with_resident_only_memory(a, b); }\n"),
            ("crates/contracts/gen-core/src/x.rs", "fn list(r: R) { r.memory_contract_fixture_registrations(); }\n"),
            ("crates/contracts/gen-core/src/x.rs", "fn list(r: R) { r.resident_only_memory_contract_registrations(); }\n"),
        )
        for rel, body in cases:
            root = self.tree({**VALID_CANONICAL_FILES, rel: body})
            violations = guard.check(root)
            self.assertEqual(len(violations), 1, (rel, body, violations))
            self.assertIn("[legacy-memory-fixture-api]", violations[0])

    def test_legacy_scope_and_behavior_apis_are_rejected(self) -> None:
        cases = (
            ("crates/contracts/gen-core/src/x.rs", "pub trait MemoryRequestScope {}\n"),
            ("crates/contracts/gen-core/src/x.rs", "macro_rules! delegate_memory_request_scope { () => {}; }\n"),
            ("crates/contracts/gen-core/src/x.rs", "pub struct MemoryBehaviorRegistration;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "fn b(r: R) { r.with_memory_behavior(a, b); }\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn b(r: R) { r.with_memory_behavior_registration(REG); }\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "fn b(r: R) { r.register_memory_behavior(REG); }\n"),
            ("crates/contracts/gen-core/src/x.rs", "fn b(g: G) { g.begin_memory_strategy_request(c); }\n"),
            ("crates/contracts/gen-core/src/x.rs", "fn b(g: G) { g.begin_planned_memory_strategy_request(p, c); }\n"),
            ("crates/contracts/gen-core-flux3/src/x.rs", "pub trait ReferenceScope {}\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn r() { let _ = RenderRun::new(&p, &c, None); }\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "fn configure_decode(&mut self) -> Result<()> { Ok(()) }\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/lib.rs", "fn f() { provider.generate_planned_with_execution_report(a, b, c, d); }\n"),
        )
        for rel, body in cases:
            root = self.tree({**VALID_CANONICAL_FILES, rel: body})
            violations = guard.check(root)
            self.assertEqual(len(violations), 1, (rel, body, violations))
            self.assertIn("[legacy-memory-scope-api]", violations[0])

    def test_hand_authored_provider_contracts_are_rejected(self) -> None:
        cases = (
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/memory_strategy.rs",
                "fn build() -> MemoryStrategyCapability {\n"
                "    MemoryStrategyCapability { strategy: MemoryStrategy::Resident }\n"
                "}\n",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/memory_strategy.rs",
                "fn build() -> MemoryProviderContract {\n"
                "    MemoryProviderContract { provider_id: \"x\".into() }\n"
                "}\n",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/memory_strategy.rs",
                "fn mutate(c: &mut Cap) { c.support = x; }\n",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/memory_strategy.rs",
                "const S: MemoryStrategySupport = MemoryStrategySupport::Implemented;\n",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/memory_strategy.rs",
                "fn hand_match(s: Strategy) -> MemoryStrategySupport {\n"
                "    match s { _ => MemoryStrategySupport::Missing }\n"
                "}\n",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/memory_strategy.rs",
                "fn compat() -> MemoryProviderContract {\n"
                "    MemoryProviderContract::compatibility_default(\"demo\", backend())\n"
                "}\n",
            ),
        )
        for rel, body in cases:
            root = self.tree({**VALID_CANONICAL_FILES, rel: body})
            violations = guard.check(root)
            self.assertTrue(
                violations and all("[hand-authored-provider-contract]" in v for v in violations),
                (rel, body, violations),
            )

    def test_route_derivation_single_owner_and_coverage_enforced(self) -> None:
        dup_derive = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/media/mlx-gen/mlx-gen-demo/src/memory_strategy.rs": (
                    "pub fn derive_memory_contract() {}\n"
                ),
            }
        )
        violations = guard.check(dup_derive)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[single-owner-memory-derivation]", violations[0])

        missing_inline_spec = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/media/candle-gen/candle-gen-demo/src/lib.rs": (
                    "fn route() -> RouteRecord {\n"
                    "    RouteRecord {\n"
                    "        route_id: \"demo\",\n"
                    "        structure: RouteStructure { memory_contract: None, ..Default::default() },\n"
                    "        bindings: RouteBindings::generator(d, l).with_memory_registration(MEM),\n"
                    "    }\n"
                    "}\n"
                ),
            }
        )
        violations = guard.check(missing_inline_spec)
        self.assertEqual(len(violations), 2, violations)
        self.assertTrue(
            all("[route-memory-contract-derivation]" in v for v in violations),
            violations,
        )

    def test_read_only_comparisons_comments_and_tests_pass(self) -> None:
        root = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/media/mlx-gen/mlx-gen-demo/src/memory_strategy.rs": """
// MemoryContractFixtureRegistration MemoryStrategySupport::Implemented
const DOC: &str = "with_memory_fixture MemoryProviderContract::compatibility_default";

pub(crate) fn contract(&self) -> &gen_core::MemoryProviderContract {
    &self.contract
}

fn is_implemented(cap: Option<&Capability>) -> bool {
    let ok = cap.is_some_and(|c| c.support == MemoryStrategySupport::Implemented);
    let _not_imp = cap.is_none_or(|c| c.support != MemoryStrategySupport::Implemented);
    let _m = matches!(cap.map(|c| &c.support), Some(MemoryStrategySupport::Implemented));
    let _pat = match cap.map(|c| &c.support) {
        Some(MemoryStrategySupport::Implemented) => true,
        _ => false,
    };
    ok
}

fn route() -> RouteRecord {
    RouteRecord {
        route_id: "demo",
        structure: RouteStructure {
            memory_contract: Some(spec()),
            ..Default::default()
        },
        bindings: RouteBindings::generator(d, l)
            .with_memory_registration(MEM)
            .with_memory_execution_registration(EXECUTION),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn construct_in_test() {
        let _ = MemoryStrategySupport::Missing;
        let _ = MemoryProviderContract::compatibility_default("t", b());
        let _ = MemoryStrategyCapability { strategy: MemoryStrategy::Resident };
    }
}
""",
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_per_family_ios_pricing_paths_and_modules_are_rejected(self) -> None:
        rejected_cases = (
            ("crates/media/mlx-gen/mlx-gen-demo/src/ios_pricing.rs", "pub fn price() {}\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/ios_pricing/sub.rs", "pub fn sub() {}\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/ios_pricing_tests.rs", "#[test]\nfn t() {}\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "pub mod ios_pricing;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/lib.rs", "#[cfg(test)]\nmod ios_pricing {}\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/quantum_pricing.rs", "pub fn ios_pricing() {}\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/quantum_pricing.rs", "fn ios_pricing_in_regime() {}\n"),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/quantum_pricing.rs",
                "fn build() -> IosPricing {\n    IosPricing { windows: vec![], ..Default::default() }\n}\n",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/quantum_pricing.rs",
                "fn build() -> IosPricing {\n    mlx_gen::ios_pricing::IosPricing::default()\n}\n",
            ),
        )
        for rel, body in rejected_cases:
            root = self.tree({**VALID_CANONICAL_FILES, rel: body})
            violations = guard.check(root)
            self.assertTrue(
                violations and all("[per-family-ios-pricing]" in v for v in violations),
                (rel, body, violations),
            )

        allowed = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/media/mlx-gen/src/ios_pricing.rs": (
                    "pub struct IosPricing;\n"
                    "pub fn ios_pricing_helper() -> IosPricing { IosPricing }\n"
                ),
                "crates/media/mlx-gen/src/ios_pricing/plan.rs": "pub fn project() {}\n",
                "crates/media/mlx-gen/mlx-gen-demo/src/quantum_pricing.rs": (
                    "use mlx_gen::ios_pricing::{assemble_ios_pricing, IosPricing, IosQuantumProgram};\n"
                    "// mod ios_pricing;\n"
                    "const NOTE: &str = \"ios_pricing.rs\";\n"
                    "pub fn quantum_program() -> IosQuantumProgram { todo!() }\n"
                    "pub fn inspect(_p: &IosPricing) -> usize { 0 }\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    fn ios_pricing() -> super::IosPricing {\n"
                    "        super::IosPricing::default()\n"
                    "    }\n"
                    "}\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/anchor_tests.rs": (
                    "fn ios_pricing() -> IosPricing { IosPricing::default() }\n"
                ),
            }
        )
        self.assertEqual(guard.check(allowed), [])

    def test_audio_routes_require_computed_memory_contract_and_forbid_hand_authored_contracts(
        self,
    ) -> None:
        missing_spec = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/audio/candle-audio-demo/src/model.rs": (
                    "pub fn route() -> RouteRecord {\n"
                    "    RouteRecord { route_id: \"demo\", ..Default::default() }\n"
                    "}\n"
                ),
            }
        )
        violations = guard.check(missing_spec)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[route-memory-contract-derivation]", violations[0])

        hand_authored = self.tree(
            {
                **VALID_CANONICAL_FILES,
                "crates/audio/candle-audio-demo/src/weight_plan.rs": (
                    "fn build() -> MemoryProviderContract {\n"
                    "    MemoryProviderContract { provider_id: \"demo\".into() }\n"
                    "}\n"
                ),
            }
        )
        violations = guard.check(hand_authored)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[hand-authored-provider-contract]", violations[0])


if __name__ == "__main__":
    unittest.main()
