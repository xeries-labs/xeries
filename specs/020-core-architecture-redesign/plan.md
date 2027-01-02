# Implementation Plan: Core 5-Layer Architecture Redesign (`xeries` v0.3.0)

**Branch**: `feat/020-core-architecture-redesign` | **Date**: 2027-01-02 | **Spec**: [spec.md](./spec.md)
**Home repo**: xeries
**Input**: Feature specification from `/specs/020-core-architecture-redesign/spec.md` and [`docs/architecture/adr-001-core-redesign.md`](../../docs/architecture/adr-001-core-redesign.md)

## Summary

Consolidate `v0.2.1` and unmerged feature branches `feat/008-shapiq-explainer`, `feat/015-grouped-conditional-pfi`, and `feat/016-scaler-aware-attributions` into a clean 5-layer architecture for `xeries v0.3.0`:
1. **`xeries.core`** split into `data.py` (`PanelData`), `protocols.py` (small `@runtime_checkable` capability protocols), `scaling.py` (exact 4-point affine inverse scaling), and `results.py` (`BaseResult` + 4 frozen, uniformly serializable result types: `ImportanceResult`, `AttributionResult`, `InteractionResult`, `AggregatedResult`).
2. **`xeries.adapters`** (`SklearnAdapter`, `SkforecastAdapter`, `from_skforecast`) implementing `TabularModel`, `TreeModelProvider.get_tree_model()`, and `PanelDataExtractor.to_panel_data()`.
3. **`xeries.partitioners`** (`ManualPartitioner`, multi-column `TreePartitioner`).
4. **`xeries.explainers`** (`PFIExplainer`, `SHAPExplainer`, `SHAPIQExplainer`) with uniform constructor/call lifecycle and explicit `conditioning: Literal["global", "series", "tree", "manual"]`.
5. **`xeries.structure`** (FPP3 `SeriesStructure` for `/`, `*`, and mixed structures; pure post-hoc `aggregate()`; protocol-based `StructuredExplainer`).
6. **Slim `xeries/__init__.py` (~16 symbols, zero `matplotlib` import)** + lazy **`xeries.viz`** (`importance.py`, `shap.py`, `interactions.py`, `structure.py`).

## Technical Context

**Language/Version**: Python >=3.11 (aligned with constitution and `pyproject.toml`).
**Primary Dependencies**: Core `numpy`, `pandas`, `scikit-learn`, `joblib`, `shap` (lazy-imported inside `explainers/shap.py` so `import xeries` stays fast and serialization has zero `shap` import); optional extras `skforecast>=0.21.0`, `shapiq>=1.0`, `causal-discovery`, `darts`; `matplotlib>=3.8` imported strictly inside `xeries.viz`.
**Storage**: Self-contained `.npz` archives (UTF-8 JSON header + `float64` NumPy arrays, `allow_pickle=False`) via `.save()` / `.load()` on all 4 result classes.
**Testing**: `pytest` — failing contract tests committed per phase before production implementation (Principle III), including subprocess import-isolation test (`"matplotlib" not in sys.modules`), zero-`shap`/`shapiq` deserialization tests, FPP3 structure tests, and ported P4/P5/P6 math contracts from `008`/`015`/`016`.
**Target Platform**: Library; Linux / macOS / Windows; CPU-only.
**Project Type**: Single-project Python library (`src/xeries/`).
**Performance Goals**: Zero `matplotlib`/`shap`/`shapiq` overhead on `import xeries`; parse DataFrame once into `PanelData`; batched `explain_X(..., n_jobs=...)` for TreeSHAP-IQ; vectorized row-index permutation for grouped PFI.
**Constraints**: Zero circular imports across the 5 layers; zero class-name string dispatch; zero `lightgbm` runtime dependency; `shapiq` strictly optional/lazy; `allow_pickle=False` on all `.load()` calls.
**Scale/Scope**: Complete `v0.3.0` core library surface feeding `xeries-bench` (`009`, `017`, `018`, `019`) and `xeries-dashboard` (`013`).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Reference: `.specify/memory/constitution.md` (v1.3.0).

| Principle | Gate question | Verdict (Pass / Needs justification / N/A) | Notes |
| --- | --- | --- | --- |
| I. Specs before code | Does this feature have a `spec.md` authored before any implementation commit? For Backfilled items, is the "Backfilled from implementation" banner present? | Pass | ADR-001 (`docs/architecture/adr-001-core-redesign.md`) and `specs/020-core-architecture-redesign/{spec.md, plan.md, tasks.md}` are authored and reviewed **before** any `src/` refactor commit; roadmap row `020-core-architecture-redesign` is added in `xeries-governance` `feat/roadmap-v1.4.0`. |
| II. Agent-agnosticism | Does this plan avoid introducing agent-specific constructs (Copilot-only / Cursor-only prompts) in `src/`, `tests/`, or `docs/`? Shim-only additions are fine and live in per-agent directories of the consumer repo. | Pass | All ADR, spec, code, test, and manual artifacts are standard Python/Markdown with zero agent-coupled constructs. |
| III. Test-first for new contracts | Is there at least one failing contract test planned (or present, for backfills) for every new public symbol? | Pass | Every new layer (`PanelData`, protocols, 4 result classes + `.save()`/`.load()`, adapters `to_panel_data`, `PFIExplainer`/`SHAPExplainer`/`SHAPIQExplainer`, `SeriesStructure`/`aggregate`/`StructuredExplainer`, slim `__init__` + lazy `viz`) has dedicated failing contract tests scheduled ahead of implementation in `tasks.md`. |
| IV. Typed public surface | Are all new public symbols typed? Will `ty check src` and `ruff` pass? | Pass | Every module uses `from __future__ import annotations`, complete parameter/return annotations, and `@runtime_checkable` protocols; verified via `uv run ty check src`, `uv run ruff check src tests`, and `uv run ruff format --check src tests`. |
| V. Reproducibility discipline (bench only) | If Home repo is `xeries-bench`: is there a single `uv run` entrypoint, explicit seeding, a pinned `xeries` dependency, and a <60s CI smoke test? | N/A | Home repo is `xeries`. Explicit `np.random.default_rng` / `SeedSequence` seeding (with `random_state=0` valid) is still strictly enforced across all explainers and partitioners. |
| Repo scope | Does this plan respect the Repo-scope table in the constitution? Specifically: are `lightgbm`, `shapiq`, notebook-heavy artefacts kept out of `xeries` runtime deps and confined to `xeries-bench` (or to `xeries`'s optional extras)? | Pass | `shapiq` and `skforecast` stay in `[project.optional-dependencies]`; `lightgbm` is NOT a runtime dep; `xeries.viz` stays pure `matplotlib` (static plots); HTML dashboards stay in `xeries-dashboard`; benchmark DGPs/harnesses stay in `xeries-bench`. |

## Project Structure

### Documentation (this feature)

```text
docs/architecture/
└── adr-001-core-redesign.md         # Architecture Decision Record (6 locked decisions + examples + migration map)

specs/020-core-architecture-redesign/
├── spec.md                          # Feature specification
├── plan.md                          # This implementation plan + Constitution Check
└── tasks.md                         # Phased implementation checklist (red -> green per layer)
```

### Source Code (repository root — target layout after approval)

```text
src/xeries/
├── __init__.py                      # ~16 core symbols; ZERO matplotlib/shap/shapiq eager import
├── _version.py
├── core/
│   ├── __init__.py
│   ├── data.py                      # PanelData (frozen, invariant-checked, from_dataframe, slice)
│   ├── protocols.py                 # TabularModel, TreeModelProvider, PanelDataExtractor, LocalResultProtocol, Base*
│   ├── results.py                   # BaseResult, ImportanceResult, AttributionResult, InteractionResult, AggregatedResult
│   └── scaling.py                   # extract_affine_params, resolve_row_affine_params
├── adapters/
│   ├── __init__.py
│   ├── base.py                      # BaseAdapter convenience ABC
│   ├── sklearn.py                   # SklearnAdapter (get_tree_model, to_panel_data)
│   └── skforecast.py                # SkforecastAdapter, from_skforecast (get_tree_model, to_panel_data)
├── partitioners/
│   ├── __init__.py
│   ├── manual.py                    # ManualPartitioner (single & multi-column)
│   └── tree.py                      # TreePartitioner (single & multi-column group exclusion)
├── explainers/
│   ├── __init__.py
│   ├── pfi.py                       # PFIExplainer (conditioning, feature_groups, r2 sign fix, SeedSequence)
│   ├── shap.py                      # SHAPExplainer (TreeModelProvider unwrap, _level_skforecast, output_scale)
│   └── shapiq.py                    # SHAPIQExplainer (lazy shapiq, Tree/Tabular, batched explain_X, single-leaf guard)
├── structure/
│   ├── __init__.py
│   ├── definition.py                # SeriesStructure (nested /, crossed *, mixed formulas + mapping/regex)
│   ├── aggregator.py                # aggregate(result, structure) -> AggregatedResult
│   └── explainer.py                 # StructuredExplainer (protocol dispatch, zero string matching)
└── viz/
    ├── __init__.py                  # Lazy plotting namespace
    ├── importance.py                # plot_importance_*
    ├── shap.py                      # plot_shap_*
    ├── interactions.py              # plot_interaction_*, plot_transient_interactions
    └── structure.py                 # plot_structure_*

tests/
├── unit/
│   ├── test_core_data.py            # PanelData invariants, from_dataframe, slice
│   ├── test_core_protocols.py       # Protocol conformance & lazy-import isolation test
│   ├── test_core_results.py         # All 4 result classes + zero-shap/shapiq .npz/.dict roundtrip
│   ├── test_core_scaling.py         # Affine scaling math & non-affine rejection
│   ├── test_adapters.py             # SklearnAdapter & SkforecastAdapter to_panel_data / get_tree_model
│   ├── test_partitioners.py         # TreePartitioner & ManualPartitioner (single + multi-column)
│   ├── test_pfi.py                  # PFIExplainer (conditioning modes, feature_groups, r2, seed=0)
│   ├── test_shap.py                 # SHAPExplainer (tree unwrap, _level_skforecast, output_scale)
│   ├── test_shapiq.py               # SHAPIQExplainer (k-SII efficiency, mask, single-leaf guard, tabular)
│   └── test_structure.py            # SeriesStructure (/, *, mixed), aggregate(), StructuredExplainer
└── viz/
    ├── test_importance_shap_plots.py
    ├── test_interaction_plots.py
    └── test_structure_plots.py
```

**Structure Decision**: Single-project 5-layer library layout under `src/xeries/` with strict downward dependency ordering (`viz` → `structure` → `explainers` → `adapters`/`partitioners` → `core`).

## Phased Rollout Strategy (Post-Approval)

Implementation proceeds strictly bottom-up by layer, with failing contract tests committed before each layer's code (Constitution Principle III):

1. **Phase A — Layer 1 (`xeries.core`)**: `PanelData`, capability `Protocol`s, `scaling.py`, `BaseResult` + 4 frozen serializable results (`.save()`/`.load()`/`.to_dict()`/`.from_dict()`).
2. **Phase B — Layer 2 (`xeries.adapters` & `xeries.partitioners`)**: `SklearnAdapter`/`SkforecastAdapter` `to_panel_data()` + `get_tree_model()`; port multi-column `TreePartitioner` & `ManualPartitioner` from `feat/015`.
3. **Phase C — Layer 3 (`xeries.explainers`)**: `PFIExplainer` (porting `feat/015`), `SHAPExplainer` (porting `feat/016`), `SHAPIQExplainer` (porting `feat/008` + `feat/016`).
4. **Phase D — Layer 4 (`xeries.structure`)**: FPP3 `SeriesStructure` (`/`, `*`, mixed), pure post-hoc `aggregate()`, protocol-based `StructuredExplainer` (replacing `xeries.hierarchy`).
5. **Phase E — Layer 5 (`xeries.viz` & slim `xeries/__init__.py`)**: Move plotting to lazy `xeries.viz`, slim root `__init__.py` (~16 symbols, zero `matplotlib` import), remove old modules (`importance/`, `hierarchy/`, `visualization/`).
6. **Phase F — Docs, Examples & Quality Gates**: Update `docs/` manual, API reference, `README.md`, `examples/` notebooks, and verify `ruff`, `ty`, `pytest`, and `mkdocs build --strict` all exit `0` prior to tagging `v0.3.0`.

## Complexity Tracking

No constitution violations; all gates pass.
