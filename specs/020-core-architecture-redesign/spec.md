# Feature Specification: Core 5-Layer Architecture Redesign (`xeries` v0.3.0)

**Feature Branch**: `feat/020-core-architecture-redesign`
**Created**: 2027-01-02
**Status**: Draft (awaiting user review of ADR-001 + spec before implementation)
**Home repo**: xeries
**Input**: User description: "Redesign `xeries` core around 6 locked architectural decisions (ADR-001): `PanelData`, capability Protocols, `PFIExplainer`/`SHAPExplainer`/`SHAPIQExplainer` with explicit `conditioning`, method-agnostic serializable results (`ImportanceResult`/`AttributionResult`/`InteractionResult`/`AggregatedResult`), FPP3 `SeriesStructure` + composable post-hoc transforms, and slim root `__init__.py` + lazy `xeries.viz` — consolidating unmerged `008`/`015`/`016` prior to `v0.3.0`."

> **Architecture Decision Record**: See [`docs/architecture/adr-001-core-redesign.md`](../../docs/architecture/adr-001-core-redesign.md) for the full diagnosis, rationale, SE principles, P4/P5/P6 end-to-end code examples, and migration map from `v0.2.1` and unmerged `feat/008`/`015`/`016`.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Parse-Once `PanelData` & Capability-Protocol Adapters (Priority: P1)

A practitioner fits a multi-series `skforecast` or `scikit-learn` forecaster (with optional per-series `StandardScaler`/`MinMaxScaler`/`RobustScaler` and external metadata columns such as `state_id`, `store_id`, `cat_id`) and calls `panel = adapter.to_panel_data(metadata=...)` once. Every downstream explainer accepts `PanelData` (or a plain `pd.DataFrame` normalized once at the boundary via `PanelData.from_dataframe`), unwraps tree models via `TreeModelProvider.get_tree_model()`, and never duplicates series-column or timestamp parsing logic.

**Why this priority**: Foundation for all explainers, structure aggregations, and post-hoc transforms (Decisions 1 & 2).

**Independent Test**: Construct a `PanelData` directly and via `SkforecastAdapter.to_panel_data()` and `SklearnAdapter.to_panel_data()`; verify row-alignment invariants (`len(y) == len(X)`, `len(series_ids) == len(X)`, `len(timestamps) == len(X)`, `len(metadata) == len(X)`), decoded series IDs, attached per-series `scalers`, synchronized `panel.slice(mask)`, and `@runtime_checkable` conformance to `TabularModel`, `TreeModelProvider`, and `PanelDataExtractor`.

**Acceptance Scenarios**:

1. **Given** mismatched lengths between `X` and `y`/`series_ids`/`timestamps`/`metadata`, **When** `PanelData(...)` is constructed, **Then** a `ValueError` is raised immediately at the boundary.
2. **Given** a fitted `ForecasterRecursiveMultiSeries(..., encoding="ordinal", transformer_series=StandardScaler())`, **When** `adapter.to_panel_data(metadata=meta_df)` is called, **Then** the returned `PanelData` contains `X` (preserving `_level_skforecast`), `y`, decoded `series_ids`, `DatetimeIndex` `timestamps`, `scalers` keyed by decoded names and ordinal codes, and `metadata`.
3. **Given** a custom predictor implementing only `predict(X)`, **When** checked against `TabularModel` and `TreeModelProvider`, **Then** `isinstance(pred, TabularModel)` is `True` and `isinstance(pred, TreeModelProvider)` is `False`.

---

### User Story 2 - Unified Explainers with Explicit `conditioning` (Priority: P1)

A practitioner runs `PFIExplainer`, `SHAPExplainer`, and `SHAPIQExplainer` with a uniform constructor/call lifecycle (`Explainer(model, ..., background=None)` → `.explain(data, ...)`), explicit `conditioning: Literal["global", "series", "tree", "manual"]`, and method-agnostic immutable results (`ImportanceResult`, `AttributionResult`, `InteractionResult`) carrying a shared `BaseResult` envelope (`method`, `conditioning`, `feature_names`, `scale_space`, `schema_version`, `provenance`). All P4 (`feature_groups`, `r2` sign fix, `random_state=0` `SeedSequence`, affine scaling) and P6 (TreeSHAP-IQ `k-SII`, `_level_skforecast` player preservation, batched `explain_X`, single-leaf tree guard, 1st-order SHAP baseline) capabilities are preserved cleanly.

**Why this priority**: Core analytical engine covering P3, P4, P5, and P6 (Decisions 3 & 4).

**Independent Test**: Run `PFIExplainer(adapter, metric="r2", conditioning="tree", random_state=0).explain(panel, feature_groups=...)`, `SHAPExplainer(adapter, conditioning="series", output_scale="original").explain(panel)`, and `SHAPIQExplainer(adapter, index="k-SII", max_order=2, output_scale="original").explain(panel, mask=...)` on a 7-feature scaled multi-series model; assert exact `r2` positive sign, `random_state=0` determinism, exact SHAP additivity and `k-SII` efficiency (`< 1e-6`) in original demand units, and populated `BaseResult` envelope fields.

**Acceptance Scenarios**:

1. **Given** `PFIExplainer` with `conditioning` in `{"global", "series", "tree", "manual"}`, **When** `explain(panel, feature_groups=...)` runs, **Then** joint within-group row permutation respects the chosen conditioning strategy, `TreePartitioner` excludes all group columns, `metric="r2"` yields positive drops, and `random_state=0` is deterministic.
2. **Given** `SHAPExplainer` or `SHAPIQExplainer` with a `TreeModelProvider` adapter, **When** `explainer_type="auto"`, **Then** `get_tree_model()` unwraps the tree estimator, `_level_skforecast` is preserved in `feature_names`, and `TreeExplainer` is selected (never silently falling back to `KernelExplainer`/`TabularExplainer`).
3. **Given** a non-tree model and `background` data, **When** `SHAPExplainer` or `SHAPIQExplainer` runs with `conditioning="series"` or `"global"`, **Then** results are deterministic under fixed `random_state` and record `conditioning` in the result envelope.

---

### User Story 3 - Uniform Zero-Dependency Serialization for All Result Types (Priority: P1)

A downstream benchmark (`xeries-bench`) saves any explanation output (`ImportanceResult`, `AttributionResult`, `InteractionResult`, `AggregatedResult`) via `result.save(path)` or `result.to_dict()`, and `xeries-dashboard` (`specs/013`) reloads it via `ResultClass.load(path)` or `ResultClass.from_dict(payload)` in an environment **without `shap` or `shapiq` installed**.

**Why this priority**: Enforces the program's cross-repo boundary (`xeries-dashboard` MUST NOT depend on `shapiq` or train models) with one consistent I/O contract (Decision 4).

**Independent Test**: Roundtrip all 4 result classes (`ImportanceResult`, `AttributionResult`, `InteractionResult`, `AggregatedResult`) through `.to_dict()`/`.from_dict()` AND `.save(tmp_path / "r.npz")`/`.load(...)` while `builtins.__import__` blocks both `shap` and `shapiq`; assert lossless equality of arrays, `feature_names`, `series_ids`, `timestamps`, `metadata`, `scale_space`, `schema_version`, and `provenance`, with `allow_pickle=False`.

**Acceptance Scenarios**:

1. **Given** any of the 4 result types, **When** saved via `.save(path)` and loaded via `.load(path)` with `shap` and `shapiq` blocked, **Then** deserialization succeeds with `allow_pickle=False` and preserves all fields losslessly.

---

### User Story 4 - FPP3 `SeriesStructure` & Composable Post-Hoc Transforms (Priority: P2)

A practitioner works with nested hierarchies (`state / store / item`), grouped/crossed panels (`state * category` — M5 P5's 9 cohorts), or mixed structures (`(state / store) * (cat / dept)` — full M5). For local results (`AttributionResult`, `InteractionResult`), they compose pure post-hoc operations (`result.slice(mask)`, `result.inverse_transform(scalers)`, `aggregate(result, structure)`) without re-running the explainer. For non-local PFI, they wrap `PFIExplainer` in protocol-based `StructuredExplainer(pfi, structure)` (which NEVER dispatches on class-name strings!).

**Why this priority**: Eliminates `HierarchicalExplainer`'s `if "SHAP" in class_name` bug and unifies P3, P5, and P6 structural analysis (Decision 5).

**Independent Test**: Define nested (`"state / store"`), crossed (`"state * category"`), and mixed (`"(state / store) * category"`) `SeriesStructure`s; run `aggregate(shap_res, structure)`, `aggregate(shapiq_res, structure)`, and `StructuredExplainer(pfi, structure).explain(panel)`; verify every level and cohort matches expected FPP3 groupings and that `SHAPIQExplainer` works seamlessly with both `aggregate()` and `StructuredExplainer`.

**Acceptance Scenarios**:

1. **Given** `SeriesStructure.from_formula("state * category")`, **When** cohorts are resolved against `PanelData.metadata`, **Then** levels include `["global", "state", "category", "state*category"]` with exact Cartesian cohorts.
2. **Given** an `AttributionResult` or `InteractionResult`, **When** `aggregate(result, structure)` is called, **Then** an `AggregatedResult` is returned with zero explainer re-execution and zero class-name string checks.
3. **Given** `result.slice(mask)` followed by `result.inverse_transform(scalers)`, **Then** neither call mutates the input and additivity / `k-SII` efficiency holds on the sliced original-scale result.

---

### User Story 5 - Slim Root Namespace & Lazy `xeries.viz` (Priority: P2)

A headless benchmark or CLI runs `import xeries` without triggering `matplotlib` import overhead, and imports plotting helpers explicitly from `xeries.viz` when generating figures.

**Why this priority**: Keeps `import xeries` fast and clean (~16 core symbols vs. 39) while keeping static matplotlib plotting in `xeries` per constitution Repo scope (Decision 6).

**Independent Test**: Execute `python -c "import sys, xeries; assert 'matplotlib' not in sys.modules"` in a fresh subprocess; assert `len(xeries.__all__) <= 18` and that all plotting helpers live under `xeries.viz` and return `(Figure, Axes)` without calling `plt.show()` or requiring `shapiq`.

**Acceptance Scenarios**:

1. **Given** a fresh Python process, **When** `import xeries` executes, **Then** `"matplotlib"` is NOT present in `sys.modules`.
2. **Given** `from xeries.viz import plot_importance_bar, plot_shap_bar, plot_interaction_heatmap, plot_transient_interactions, plot_structure_heatmap`, **When** called on the corresponding redesigned result objects, **Then** each returns `(Figure, Axes)` without mutating inputs.

---

### Edge Cases

- **Plain DataFrame input**: Explainers MUST accept raw `pd.DataFrame` (auto-wrapped via `PanelData.from_dataframe`) as well as pre-built `PanelData`.
- **Invalid formula syntax in `SeriesStructure.from_formula`**: Empty string, unbalanced parentheses, adjacent operators (`"a // b"`), or columns missing from `metadata`/`X` MUST raise `ValueError` or `KeyError` clearly.
- **Degenerate single-leaf LightGBM trees in `SHAPIQExplainer`**: MUST retain the `TypeError` → clear `ValueError` guard from `008`.
- **Non-affine scalers in `inverse_transform`**: MUST retain the 4-point linearity check raising `ValueError` from `016`.
- **Missing optional dependencies (`shapiq`, `skforecast`)**: Lazy imports MUST raise actionable `ImportError` (`pip install xeries[shapiq]` / `xeries[skforecast]`).
- **Removed dead stubs**: `CausalExplainer`, `CausalResult`, and `RefutationResult` are removed cleanly (tracked for future `specs/011-causal-feature-importance`).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (`PanelData` in `xeries.core.data`)**: Frozen dataclass holding `(X, y, series_ids, timestamps, scalers, metadata)` with construction-time length/alignment validation, `PanelData.from_dataframe(...)`, and synchronized `PanelData.slice(mask)`.
- **FR-002 (Capability `Protocol`s in `xeries.core.protocols`)**: `@runtime_checkable` protocols `TabularModel`, `TreeModelProvider`, `PanelDataExtractor`, `LocalResultProtocol`, plus abstract bases `BasePartitioner` and `BaseExplainer`.
- **FR-003 (Affine Scaling in `xeries.core.scaling`)**: `extract_affine_params` and `resolve_row_affine_params` implementing exact 4-point `{-1, 0, 1, 2}` linearity verification, slope-only scaling for attributions/interactions, and full affine scaling for baselines.
- **FR-004 (Method-Agnostic Immutable Results in `xeries.core.results`)**: `BaseResult` with shared envelope (`method`, `conditioning`, `feature_names`, `scale_space`, `schema_version`, `provenance`) and frozen subclasses `ImportanceResult`, `AttributionResult`, `InteractionResult`, and `AggregatedResult`, ALL implementing `.to_dataframe()`, `.to_dict()`, `.from_dict()`, `.save()`, and `.load()` (`.npz` + JSON, `allow_pickle=False`, zero `shap`/`shapiq` imports).
- **FR-005 (Framework Adapters in `xeries.adapters`)**: `SklearnAdapter` and `SkforecastAdapter` (plus `from_skforecast`) implementing `TabularModel`, `TreeModelProvider` (`get_tree_model()`), and `PanelDataExtractor` (`to_panel_data(...)` returning a fully populated `PanelData` with decoded `series_ids`, `timestamps`, `scalers`, and optional `metadata`).
- **FR-006 (Explainers in `xeries.explainers`)**: `PFIExplainer`, `SHAPExplainer`, and `SHAPIQExplainer` implementing the uniform `Explainer(model, ..., background=None)` + `.explain(data, ...)` contract with explicit `conditioning: Literal["global", "series", "tree", "manual"]`, folding in all validated math & fixes from `008`, `015`, and `016`, and removing unused `CausalExplainer` stubs.
- **FR-007 (FPP3 `SeriesStructure` & Post-Hoc Composition in `xeries.structure`)**: `SeriesStructure` supporting nested (`/`), grouped/crossed (`*`), and mixed formulas/specs over `PanelData.metadata`; pure post-hoc `aggregate(result, structure)` for `AttributionResult` and `InteractionResult`; protocol-based `StructuredExplainer` for non-local explainers (zero class-name string dispatch).
- **FR-008 (Slim Root & Lazy `xeries.viz`)**: `src/xeries/__init__.py` exports only the ~16 core symbols and NEVER imports `matplotlib`; plotting helpers live under `src/xeries/viz/{importance,shap,interactions,structure}.py` as pure `matplotlib` functions.

### Key Entities

- **`PanelData`**: Parsed, invariant-checked multi-series forecasting panel container.
- **`TabularModel` / `TreeModelProvider` / `PanelDataExtractor`**: Segregated runtime-checkable capability protocols.
- **`PFIExplainer` / `SHAPExplainer` / `SHAPIQExplainer`**: Unified explainers with explicit `conditioning`.
- **`ImportanceResult` / `AttributionResult` / `InteractionResult` / `AggregatedResult`**: Immutable, uniformly serializable result types.
- **`SeriesStructure` / `aggregate` / `StructuredExplainer`**: FPP3 hierarchical, grouped, and mixed structural composition layer.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `import xeries` in a fresh Python process does NOT import `matplotlib`, `shap`, or `shapiq`, and `len(xeries.__all__) <= 18`.
- **SC-002**: All 4 result classes (`ImportanceResult`, `AttributionResult`, `InteractionResult`, `AggregatedResult`) pass lossless `.save()`/`.load()` and `.to_dict()`/`.from_dict()` roundtrip tests with `shap` and `shapiq` blocked from import.
- **SC-003**: All P4 (`feature_groups`, `r2` positive sign, `random_state=0` determinism, affine inverse scaling `< 1e-6`), P5 (crossed `state * category` FPP3 `SeriesStructure` + per-series PFI/SHAP), and P6 (7-feature `SkforecastAdapter` TreeSHAP-IQ `k-SII` `< 1e-6` + 1st-order SHAP baseline + `.slice()`) contract tests pass.
- **SC-004**: Zero class-name string matching (`if "SHAP" in ...`) exists anywhere in `src/xeries/`; `aggregate()` and `StructuredExplainer` work identically for `SHAPExplainer`, `SHAPIQExplainer`, and `PFIExplainer`.
- **SC-005**: `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` all exit `0`.

## Assumptions

- `xeries` is pre-`1.0` (`v0.2.1` → `v0.3.0`); breaking renames are intentional and documented in ADR-001 and release notes (no indefinite legacy shim layer).
- `shapiq>=1.0` and `skforecast>=0.21.0` remain optional extras; `lightgbm` is NEVER added to `xeries` runtime dependencies.
- `CausalExplainer`/`CausalResult`/`RefutationResult` return only under `specs/011-causal-feature-importance` once the `econml` vs `shap>=0.49.1` conflict is resolved.
- This branch (`feat/020-core-architecture-redesign`) currently delivers **ADR-001 + SDD planning artifacts ONLY** for user review; implementation commits follow after approval.
