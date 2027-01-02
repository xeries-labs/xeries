---
description: "Task list for specs/020-core-architecture-redesign (xeries v0.3.0)"
---

# Tasks: Core 5-Layer Architecture Redesign (`xeries` v0.3.0)

**Input**: Design documents from `/specs/020-core-architecture-redesign/` and `docs/architecture/adr-001-core-redesign.md`
**Prerequisites**: `spec.md`, `plan.md`, ADR-001 approval

**Tests**: Required per Constitution Principle III (failing contract tests MUST be committed before each layer's implementation).

> **Review gate**: Only Phase 1 (ADR-001 + SDD planning artifacts) executes on this review commit. Phases 2–7 begin only after the user approves ADR-001 and `spec.md`.

## Phase 1: ADR & SDD Planning (Review Gate)

- [x] T001 Author `docs/architecture/adr-001-core-redesign.md` and link in `mkdocs.yml` + `docs/architecture/index.md`.
- [x] T002 Author `specs/020-core-architecture-redesign/{spec.md, plan.md, tasks.md}` with Constitution Check gate and update `specs/README.md`.
- [x] T003 Verify `uv run mkdocs build --strict` exits `0` with `0` warnings.

---

## Phase 2: Layer 1 — Core Domain, Protocols, Scaling & Serializable Results (US1, US3)

- [ ] T004 [P] [US1/US3] Write failing contract tests in `tests/unit/test_core_data.py`, `tests/unit/test_core_protocols.py`, `tests/unit/test_core_scaling.py`, and `tests/unit/test_core_results.py` (covering `PanelData` invariants/slicing, capability protocols, 4-point affine scaling, all 4 frozen results, and zero-`shap`/`shapiq` `.save()`/`.load()`/`.to_dict()`/`.from_dict()` roundtrips with `allow_pickle=False`).
- [ ] T005 [P] [US1] Implement `PanelData` in `src/xeries/core/data.py`.
- [ ] T006 [P] [US1] Implement `TabularModel`, `TreeModelProvider`, `PanelDataExtractor`, `LocalResultProtocol`, `BasePartitioner`, and `BaseExplainer` in `src/xeries/core/protocols.py` (removing unused `CausalExplainer` stub).
- [ ] T007 [P] [US1] Port 4-point affine scaling helpers (`extract_affine_params`, `resolve_row_affine_params`) from `feat/016` into `src/xeries/core/scaling.py`.
- [ ] T008 [US3] Implement `BaseResult`, `ImportanceResult`, `AttributionResult`, `InteractionResult`, and `AggregatedResult` (with shared envelope + uniform `.npz`/JSON serialization + `.slice()` + `.inverse_transform()`) in `src/xeries/core/results.py` and export from `src/xeries/core/__init__.py`.

---

## Phase 3: Layer 2 — Adapters & Partitioners (US1, US2)

- [ ] T009 [P] [US1] Write failing contract tests in `tests/unit/test_adapters.py` and `tests/unit/test_partitioners.py` (`to_panel_data()`, `get_tree_model()`, multi-column `TreePartitioner`, `ManualPartitioner`).
- [ ] T010 [P] [US1] Refactor `src/xeries/adapters/{base,sklearn,skforecast}.py` to implement `TabularModel`, `TreeModelProvider.get_tree_model()`, and `PanelDataExtractor.to_panel_data(...)`.
- [ ] T011 [P] [US2] Port multi-column `TreePartitioner` and `ManualPartitioner` (from `feat/015`) against `PanelData` and `core/protocols.py`.

---

## Phase 4: Layer 3 — Explainers with Explicit `conditioning` (US2)

- [ ] T012 [P] [US2] Write failing contract tests in `tests/unit/test_pfi.py`, `tests/unit/test_shap.py`, and `tests/unit/test_shapiq.py` (porting and upgrading all P4/P5/P6 contracts from `feat/008`, `feat/015`, `feat/016` to the new `PFIExplainer`, `SHAPExplainer`, `SHAPIQExplainer` APIs).
- [ ] T013 [P] [US2] Implement `PFIExplainer` in `src/xeries/explainers/pfi.py` (`conditioning="global"|"series"|"tree"|"manual"`, `feature_groups`, `greater_is_better`/`r2` sign fix, `SeedSequence` `random_state=0`, returning `ImportanceResult`).
- [ ] T014 [P] [US2] Implement `SHAPExplainer` in `src/xeries/explainers/shap.py` (`TreeModelProvider` unwrap, `_level_skforecast` preservation, `conditioning="series"|"global"`, `output_scale`, returning `AttributionResult`).
- [ ] T015 [P] [US2] Implement `SHAPIQExplainer` in `src/xeries/explainers/shapiq.py` (lazy `shapiq`, `TreeExplainer`/`TabularExplainer`, batched `explain_X`, `mask`, single-leaf tree guard, `output_scale`, returning `InteractionResult`).

---

## Phase 5: Layer 4 — FPP3 `SeriesStructure` & Composable Post-Hoc Operations (US4)

- [ ] T016 [US4] Write failing contract tests in `tests/unit/test_structure.py` covering nested (`/`), crossed (`*`), and mixed FPP3 formulas over `PanelData.metadata`, `aggregate()` on both `AttributionResult` and `InteractionResult`, and protocol-based `StructuredExplainer` on `PFIExplainer` (verifying zero class-name string dispatch).
- [ ] T017 [US4] Implement `SeriesStructure` (`src/xeries/structure/definition.py`), `aggregate()` (`src/xeries/structure/aggregator.py`), and `StructuredExplainer` (`src/xeries/structure/explainer.py`).

---

## Phase 6: Layer 5 — Slim Root `__init__.py` & Lazy `xeries.viz` (US5)

- [ ] T018 [US5] Write failing contract tests for subprocess lazy import (`"matplotlib" not in sys.modules` after `import xeries`, `len(xeries.__all__) <= 18`) and `tests/viz/test_{importance_shap,interaction,structure}_plots.py`.
- [ ] T019 [US5] Implement `src/xeries/viz/{importance,shap,interactions,structure}.py`, slim `src/xeries/__init__.py` (~16 symbols, zero `matplotlib`/`shap`/`shapiq` eager import), and remove superseded pre-020 packages (`importance/`, `hierarchy/`, `visualization/`).

---

## Phase 7: Docs, Examples & Final Verification

- [ ] T020 Update `docs/` manual, API reference pages, `mkdocs.yml`, `README.md`, and `examples/` notebooks to the `v0.3.0` API (including `v0.2.1 -> v0.3.0` migration guide).
- [ ] T021 Run `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` — confirm all exit `0`.
