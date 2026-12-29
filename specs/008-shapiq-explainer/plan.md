# Implementation Plan: SHAP-IQ Feature-Interaction Explainer (`xeries.importance.shapiq`)

**Branch**: `feat/008-shapiq-explainer` | **Date**: 2026-12-29 | **Spec**: [spec.md](./spec.md)
**Home repo**: xeries
**Input**: Feature specification from `/specs/008-shapiq-explainer/spec.md`

## Summary

Implement a typed, multi-series-aware Shapley interaction explainer (`ConditionalSHAPIQ`) wrapping `shapiq.TreeExplainer` (exact TreeSHAP-IQ, default `index="k-SII"`, `max_order=2`) and `shapiq.TabularExplainer` (model-agnostic with series-specific or global conditional backgrounds), backed by a sparse-friendly, zero-`shapiq`-serializable `InteractionValuesResult` dataclass (`local_interactions`, `slice_regime`, `pairwise_matrix`, `top_interactions`, `by_series`, `save`/`load`/`to_dict`/`from_dict`), adapter unwrapping (`BaseAdapter.get_underlying_model()`), and 4 pure-`matplotlib` visualization helpers (`plot_interaction_heatmap`, `plot_interaction_bar`, `plot_interaction_network`, `plot_transient_interactions`).

## Technical Context

**Language/Version**: Python >=3.11 (aligned with constitution and `pyproject.toml`).
**Primary Dependencies**: Core `numpy`, `pandas`, `scikit-learn` (required); `shapiq>=1.0` (tested `1.4.1`) strictly behind `[project.optional-dependencies] shapiq`; `matplotlib>=3.8` for static plots (matching `xeries.visualization`).
**Storage**: Pure in-process computation plus optional `.npz` (stdlib `json` metadata + `numpy` arrays) serialization via `InteractionValuesResult.save()` / `load()`.
**Testing**: `pytest` — dedicated contract tests in `tests/unit/test_shapiq.py` and `tests/visualization/test_interaction_plots.py` committed before implementation (Principle III).
**Target Platform**: Library; Linux / macOS / Windows; CPU-only.
**Project Type**: Single-project Python library (`src/xeries/`).
**Performance Goals**: Batched execution via `shapiq.TreeExplainer.explain_X(..., n_jobs=...)` and row masking (`mask=...`) to avoid slow per-row Python loops on multi-series panels; sparse tuple dictionary representation avoids $O(n \cdot d^k)$ dense tensor blowup.
**Constraints**: `shapiq` MUST stay optional (lazy import); `InteractionValuesResult.load()` and all 4 plotting helpers MUST work with zero `shapiq` dependency (unblocking `xeries-dashboard` `specs/013`); `lightgbm` MUST NOT enter `xeries` runtime dependencies.
**Scale/Scope**: Multi-series global forecasters (e.g., 7–50 features, hundreds to thousands of explained rows, order 2–3 interactions).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Reference: `.specify/memory/constitution.md` (v1.3.0).

| Principle | Gate question | Verdict (Pass / Needs justification / N/A) | Notes |
| --- | --- | --- | --- |
| I. Specs before code | Does this feature have a `spec.md` authored before any implementation commit? For Backfilled items, is the "Backfilled from implementation" banner present? | Pass | `specs/008-shapiq-explainer/{spec.md, plan.md, tasks.md}` are authored and committed first on `feat/008-shapiq-explainer`; roadmap row `008-shapiq-explainer` already exists in `.specify/memory/roadmap.md`. |
| II. Agent-agnosticism | Does this plan avoid introducing agent-specific constructs (Copilot-only / Cursor-only prompts) in `src/`, `tests/`, or `docs/`? Shim-only additions are fine and live in per-agent directories of the consumer repo. | Pass | All code, tests, and docs are standard Python/Markdown with zero agent-coupled constructs. |
| III. Test-first for new contracts | Is there at least one failing contract test planned (or present, for backfills) for every new public symbol? | Pass | Failing contract tests in `tests/unit/test_shapiq.py` and `tests/visualization/test_interaction_plots.py` cover `ConditionalSHAPIQ`, `InteractionValuesResult`, `BaseAdapter.get_underlying_model`, and all 4 `plot_*` helpers and are committed before implementation. |
| IV. Typed public surface | Are all new public symbols typed? Will `ty check src` and `ruff` pass? | Pass | Every new module starts with `from __future__ import annotations`; all public signatures are completely typed and verified via `uv run ty check src`, `uv run ruff check src tests`, and `uv run ruff format --check src tests`. |
| V. Reproducibility discipline (bench only) | If Home repo is `xeries-bench`: is there a single `uv run` entrypoint, explicit seeding, a pinned `xeries` dependency, and a <60s CI smoke test? | N/A | Home repo is `xeries`. Explicit `np.random.default_rng(random_state)` seeding is still enforced on `ConditionalSHAPIQ`. |
| Repo scope | Does this plan respect the Repo-scope table in the constitution? Specifically: are `lightgbm`, `shapiq`, notebook-heavy artefacts kept out of `xeries` runtime deps and confined to `xeries-bench` (or to `xeries`'s optional extras)? | Pass | `shapiq>=1.0` stays in `[project.optional-dependencies] shapiq` (lazy import); `lightgbm` is NOT added to runtime deps; visualization uses `matplotlib` only; P6 benchmark DGP/metrics stay in `xeries-bench` (`009`/`017`). |

## Project Structure

### Documentation (this feature)

```text
specs/008-shapiq-explainer/
├── spec.md              # Feature specification
├── plan.md              # This implementation plan + Constitution Check
└── tasks.md             # Atomic task list
```

### Source Code (repository root)

```text
src/xeries/
├── __init__.py                        # Re-export ConditionalSHAPIQ, InteractionValuesResult, 4 interaction plots
├── adapters/
│   ├── base.py                        # BaseAdapter.get_underlying_model()
│   ├── sklearn.py                     # SklearnAdapter.get_underlying_model()
│   └── skforecast.py                  # SkforecastAdapter.get_underlying_model()
├── core/
│   ├── __init__.py                    # Re-export InteractionValuesResult
│   └── types.py                       # InteractionValuesResult(BaseResult) + zero-shapiq serialization
├── importance/
│   ├── __init__.py                    # Re-export ConditionalSHAPIQ, InteractionValuesResult
│   └── shapiq.py                      # ConditionalSHAPIQ(AttributionExplainer)
└── visualization/
    ├── __init__.py                    # Re-export 4 interaction plotting helpers
    └── interaction_plots.py           # Pure matplotlib heatmap, bar, network, transient timeline

tests/
├── unit/
│   └── test_shapiq.py                 # Contract tests for ConditionalSHAPIQ, InteractionValuesResult, adapters
└── visualization/
    └── test_interaction_plots.py      # Contract smoke tests for all 4 interaction plot functions

docs/api/
├── importance.md                      # Document ConditionalSHAPIQ
├── reference.md                       # Document InteractionValuesResult & update Planned APIs
└── visualization.md                   # Document 4 interaction plot functions
```

**Structure Decision**: Single-project library layout (`src/xeries/`, `tests/`, `docs/`) matching specs `001`–`007`.

## Design Details

1. **Adapter Unwrapping**: `BaseAdapter.get_underlying_model(self) -> Any` defaults to `return self`; `SklearnAdapter` returns `self.model`; `SkforecastAdapter` returns `self._fitted_estimator`. `ConditionalSHAPIQ` checks `isinstance(model, BaseAdapter)` (or `hasattr(model, "get_underlying_model")`) to pass raw estimators to `shapiq.TreeExplainer`, while using `SkforecastAdapter.forecaster.encoding_mapping_` to decode ordinal series codes into human-readable names for `InteractionValuesResult.series_ids`.
2. **Exact Feature Preservation**: Unlike `ConditionalSHAP._infer_feature_names` (which excludes `_level_skforecast`), `ConditionalSHAPIQ` checks `getattr(raw_model, "feature_name_", None)` and `getattr(raw_model, "feature_names_in_", None)` first, preserving `_level_skforecast` as an explicit feature player so `("_level_skforecast", "promo_a")` and `("_level_skforecast", "promo_b")` are directly explained.
3. **Degenerate Single-Leaf Tree Guard**: `shapiq 1.4.1` raises `TypeError` in `compute_empty_prediction` when a boosted tree has a single unsplit root leaf with `leaf_sample_weights=None`. `ConditionalSHAPIQ._create_tree_explainer` catches this `TypeError` and raises a clear `ValueError`.
4. **Zero-`shapiq` Serialization**: `InteractionValuesResult.save(path)` writes a `.npz` archive containing a UTF-8 JSON string under key `"__metadata__"` (`schema_version`, `feature_names`, `index`, `max_order`, `min_order`, `tuple_keys`, `has_series_ids`, `has_timestamps`, `metadata`), plus `"base_values"`, `"main_effects"`, optional `"interaction_matrix"` (shape `(n_tuples, n_samples)`), optional `"series_ids"`, and optional `"timestamps"` (ISO-8601 strings when datetime-like). `InteractionValuesResult.load(path)` reads with `np.load(..., allow_pickle=False)` — safe and completely independent of `shapiq`.
5. **Pure-Matplotlib Network & Transient Plots**: `plot_interaction_network` computes a deterministic circular node layout in `numpy` (no `networkx` dep), sizing nodes by mean `|main_effect|` and coloring/weighting edges by signed interaction strength. `plot_transient_interactions` plots day-level local curves over `timestamps` with optional rolling smoothing and shaded highlight spans.

## Complexity Tracking

No constitution violations; all gates pass.
