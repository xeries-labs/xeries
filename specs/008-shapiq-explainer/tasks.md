---
description: "Task list for specs/008-shapiq-explainer implementation"
---

# Tasks: SHAP-IQ Feature-Interaction Explainer (`xeries.importance.shapiq`)

**Input**: Design documents from `/specs/008-shapiq-explainer/`
**Prerequisites**: `spec.md`, `plan.md`

**Tests**: Required per Constitution Principle III (failing contract tests MUST be committed before implementation).

## Phase 1: Setup & SDD Scaffolding

- [x] T001 Author `specs/008-shapiq-explainer/{spec.md, plan.md, tasks.md}` with Constitution Check gate.
- [ ] T002 Update `specs/README.md` active queue status for `008-shapiq-explainer`.

---

## Phase 2: Failing Contract Tests (Principle III — Red Phase)

> **CRITICAL**: Write and commit failing tests BEFORE implementing production code.

- [ ] T003 [P] [US1] Author contract tests in `tests/unit/test_shapiq.py` covering `BaseAdapter.get_underlying_model()`, `ConditionalSHAPIQ` TreeExplainer auto-detection & exact `k-SII` efficiency, `_level_skforecast` preservation + `encoding_mapping_` series decoding, `explain(X, mask=..., n_jobs=...)`, single-leaf tree `ValueError` guard, `local_interactions()`, `slice_regime()`, `TabularExplainer` determinism (`series`/`global` backgrounds), `explain_instance()`, `explain_per_series()`, `global_interactions()`, missing-`shapiq` `ImportError`, and shapiq-free `.save()`/`.load()`/`.to_dict()`/`.from_dict()`.
- [ ] T004 [P] [US3] Author visualization contract tests in `tests/visualization/test_interaction_plots.py` covering `plot_interaction_heatmap`, `plot_interaction_bar`, `plot_interaction_network`, and `plot_transient_interactions` (returns `(Figure, Axes)`, accepts `ax`, non-mutating, zero `shapiq` dependency).

---

## Phase 3: Foundational & User Story 1 (Core Types, Adapter Unwrapping, TreeSHAP-IQ)

- [ ] T005 [P] [US1] Add `get_underlying_model() -> Any` to `BaseAdapter` (`src/xeries/adapters/base.py`), `SklearnAdapter` (`src/xeries/adapters/sklearn.py`), and `SkforecastAdapter` (`src/xeries/adapters/skforecast.py`).
- [ ] T006 [P] [US1] Implement `InteractionValuesResult(BaseResult)` in `src/xeries/core/types.py` (with `pairwise_matrix`, `get_interaction`, `top_interactions`, `by_series`, `local_interactions`, `slice_regime`, `to_dataframe`, and zero-`shapiq` `to_dict`/`from_dict`/`save`/`load`) and export from `src/xeries/core/__init__.py`.
- [ ] T007 [US1] Implement `ConditionalSHAPIQ(AttributionExplainer)` in `src/xeries/importance/shapiq.py` (TreeExplainer + TabularExplainer paths, `_level_skforecast` preservation, `encoding_mapping_` decoding, batched `explain_X`, `mask`, single-leaf tree guard, explicit `default_rng` seeding) and export from `src/xeries/importance/__init__.py`.

---

## Phase 4: User Story 3 (Pure-Matplotlib Interaction Visualization & Top-Level Exports)

- [ ] T008 [P] [US3] Implement `plot_interaction_heatmap`, `plot_interaction_bar`, `plot_interaction_network`, and `plot_transient_interactions` in `src/xeries/visualization/interaction_plots.py` and export from `src/xeries/visualization/__init__.py`.
- [ ] T009 [US3] Re-export `ConditionalSHAPIQ`, `InteractionValuesResult`, and all 4 interaction plotting functions in `src/xeries/__init__.py` (`__all__`).

---

## Phase 5: Docs & Full Verification Gates

- [ ] T010 [P] Update `docs/api/{importance,reference,visualization}.md` and `README.md` to document `ConditionalSHAPIQ`, `InteractionValuesResult`, and interaction plots.
- [ ] T011 Run `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` — confirm all exit `0`.
