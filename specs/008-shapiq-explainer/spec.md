# Feature Specification: SHAP-IQ Feature-Interaction Explainer (`xeries.importance.shapiq`)

**Feature Branch**: `feat/008-shapiq-explainer`
**Created**: 2026-12-29
**Status**: Active
**Home repo**: xeries
**Input**: User description: "Implement `specs/008-shapiq-explainer` providing `ConditionalSHAPIQ`, `InteractionValuesResult`, `BaseAdapter.get_underlying_model()`, shapiq-free serialization, and matplotlib interaction plots for multi-series global forecasters (ICCCI 2026 P6)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Exact TreeSHAP-IQ Interaction Explanations for Multi-Series Tree Forecasters (Priority: P1)

A forecasting practitioner trains a global tree-based multi-series forecaster (e.g., `RandomForestRegressor`, `ExtraTreesRegressor`, `LGBMRegressor`, directly or via `SkforecastAdapter` / `SklearnAdapter`) with lag features, series identifier (`_level_skforecast`), and shared exogenous indicators (`promo_a`, `promo_b`, `weekend`). They want exact pairwise and higher-order Shapley interaction values (`k-SII`, `SII`, `STII`, `FSII`, `BII`, `SV`) with automatic adapter unwrapping, exact preservation of `_level_skforecast` as an interactive player, human-readable series-ID decoding, and day-level local trajectories.

**Why this priority**: Core MVP delivering P6 (*Uncovering Transient Feature Interactions in Multi-Series Forecasting via Shapley Interaction Quantification*, ICCCI 2026, Springer LNCS 16909) and unblocking `xeries-bench` `specs/009-interaction-benchmark`.

**Independent Test**: Fit a multi-series `ForecasterRecursiveMultiSeries` (with `RandomForestRegressor` or `ExtraTreesRegressor`, `lags=[1, 2, 7]`, `encoding="ordinal"`, and shared exog `["promo_a", "promo_b", "weekend"]`), wrap with `SkforecastAdapter`, instantiate `ConditionalSHAPIQ(adapter, max_order=2, index="k-SII")`, call `explain(X, mask=...)`, and assert `isinstance(result, InteractionValuesResult)`, exact `k-SII` efficiency ($\phi_0 + \sum_i \phi_i + \sum_{i<j} \phi_{ij} \approx \hat{y}$), `_level_skforecast` included in `result.feature_names`, decoded series names in `result.series_ids`, and day-level local rows returned by `result.local_interactions()`.

**Acceptance Scenarios**:

1. **Given** a tree model wrapped in `SkforecastAdapter` or `SklearnAdapter` with `explainer_type="auto"`, **When** `ConditionalSHAPIQ(adapter, max_order=2)` runs `explain(X)`, **Then** the adapter is unwrapped via `get_underlying_model()`, `shapiq.TreeExplainer` is selected, and exact `k-SII` efficiency holds within `1e-6`.
2. **Given** a `skforecast` training matrix with `_level_skforecast` in `X.columns` and `DatetimeIndex`, **When** `explain(X, mask=active_mask, n_jobs=1)` is called, **Then** `_level_skforecast` is preserved as a model feature, `result.series_ids` contains decoded series names from `encoding_mapping_`, `result.timestamps` aligns with the masked `DatetimeIndex`, and `explain_X` is used in batch.
3. **Given** an `InteractionValuesResult`, **When** `local_interactions(pairs=[("_level_skforecast", "promo_a")], series_id="product_a")` is called, **Then** a DataFrame with columns `["timestamp", "series_id", "features", "value"]` is returned containing day-level local interaction values.

---

### User Story 2 - Model-Agnostic Conditional Background `TabularExplainer` & Per-Series Slicing (Priority: P2)

A practitioner with a non-tree model (e.g., `Ridge`, `MLPRegressor`, or custom `ModelProtocol`) wants Shapley interaction values computed with series-specific or global conditional backgrounds, deterministic RNG seeding, per-series splits (`explain_per_series`), single-instance explanation (`explain_instance`), and optional regime filtering (`slice_regime`).

**Why this priority**: Ensures framework-agnostic coverage consistent with `ConditionalSHAP` (spec 005) and prepares optional regime-conditioned aggregation (`slice_regime`) for follow-up research without coupling to tree-only models.

**Independent Test**: Fit a linear/MLP sklearn regressor on multi-series data, instantiate `ConditionalSHAPIQ(model, background_data=X_train, series_col="level", explainer_type="auto", background_strategy="series", budget=32, random_state=42)`, run `explain(X_test)` twice with the same seed, and assert identical deterministic results, valid `explain_per_series` dictionary keys, and exact row-subsetting in `result.slice_regime(mask)`.

**Acceptance Scenarios**:

1. **Given** a non-tree `ModelProtocol` and `background_data`, **When** `explainer_type="auto"` is used, **Then** `shapiq.TabularExplainer` is selected with series-specific backgrounds (`background_strategy="series"`) or global backgrounds (`"global"`).
2. **Given** fixed `random_state`, **When** `explain(X)` is called on two identically constructed `ConditionalSHAPIQ` instances, **Then** `base_values`, `main_effects`, and all `interaction_values` arrays are identical (`np.allclose`).
3. **Given** an `InteractionValuesResult`, **When** `result.slice_regime(mask)` is called with a boolean mask or callable, **Then** a new `InteractionValuesResult` is returned with all arrays, `series_ids`, `timestamps`, and `data` filtered without mutating the original result.

---

### User Story 3 - Dashboard-Safe Serialization & Publication-Ready Matplotlib Plots (Priority: P2)

A user (or downstream `xeries-dashboard` consumer under `specs/013-dashboard`) wants to save an `InteractionValuesResult` to disk, reload it in an environment **without `shapiq` installed**, and render publication-ready matplotlib plots (pairwise heatmap, interaction bar chart, interaction network graph, and transient local timeline).

**Why this priority**: Enforces the constitution's Repo-scope boundary (`xeries-dashboard` MUST NOT depend on `shapiq` at runtime) and provides static visualizations consistent with `specs/007-visualization`.

**Independent Test**: Save an `InteractionValuesResult` via `result.save(path)`, reload via `InteractionValuesResult.load(path)` (and roundtrip `to_dict`/`from_dict`) with `shapiq` blocked from import, assert bit-exact numeric equality, and call all 4 plotting helpers (`plot_interaction_heatmap`, `plot_interaction_bar`, `plot_interaction_network`, `plot_transient_interactions`) asserting each returns `(Figure, Axes)`, accepts `ax`, and does not mutate `result`.

**Acceptance Scenarios**:

1. **Given** an `InteractionValuesResult`, **When** `save(path)` and `InteractionValuesResult.load(path)` execute in an environment where `import shapiq` raises `ImportError`, **Then** reload succeeds and preserves `feature_names`, `index`, `max_order`, `min_order`, `base_values`, `main_effects`, `interaction_values`, `series_ids`, `timestamps`, and `metadata`.
2. **Given** an `InteractionValuesResult`, **When** each of the 4 plotting functions is called with and without an explicit `ax`, **Then** each returns `(matplotlib.figure.Figure, matplotlib.axes.Axes)`, does not call `plt.show()`, and leaves the input result unchanged.

---

### Edge Cases

- **Missing optional dependency (`shapiq`)**: Instantiating `ConditionalSHAPIQ` when `shapiq` is not installed MUST raise `ImportError` with installation guidance (`pip install xeries[shapiq]`).
- **Missing `background_data` on tabular path**: Selecting `explainer_type="tabular"` (or auto-detecting a non-tree model) with `background_data=None` MUST raise `ValueError`.
- **Invalid `index`, `max_order`, `explainer_type`, or `background_strategy`**: MUST raise `ValueError` at construction time.
- **Degenerate single-leaf tree models (known `shapiq 1.4.1` LightGBM bug)**: If `shapiq.TreeExplainer` raises `TypeError` (e.g. `unsupported operand type(s) for *: 'float' and 'NoneType'` on an unsplit single-leaf tree), `ConditionalSHAPIQ` MUST catch and raise a clear `ValueError` explaining that degenerate/constant single-leaf trees are unsupported by `shapiq.TreeExplainer`.
- **Empty mask in `explain(X, mask=...)` or `slice_regime(mask)`**: MUST raise `ValueError` rather than failing cryptically inside `shapiq`.
- **Unknown feature name in `get_interaction` / `local_interactions`**: MUST raise `KeyError` naming the unknown feature.
- **Missing `series_ids` or `timestamps` when calling `by_series()` or `local_interactions()`**: `by_series()` raises `ValueError` if `series_ids is None`; `local_interactions()` falls back to integer sample index when `timestamps is None`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (`BaseAdapter.get_underlying_model`)**: `BaseAdapter` MUST provide `get_underlying_model(self) -> Any` returning `self` by default; `SklearnAdapter` MUST return `self.model`; `SkforecastAdapter` MUST return `self._fitted_estimator`.
- **FR-002 (`ConditionalSHAPIQ` constructor & auto-detection)**: `ConditionalSHAPIQ` MUST inherit `AttributionExplainer`, accept `(model, background_data=None, *, series_col="level", time_col=None, max_order=2, min_order=0, index="k-SII", explainer_type="auto", background_strategy="series", n_background_samples=100, imputer="marginal", budget=None, n_jobs=None, random_state=None, explainer=None)`, lazy-import `shapiq`, unwrap `BaseAdapter` via `get_underlying_model()`, auto-select `shapiq.TreeExplainer` for supported tree models (`shapiq.explainer.tree.validation.SUPPORTED_MODELS`) and `shapiq.TabularExplainer` otherwise, and use `np.random.default_rng(random_state)` exclusively (no global RNG).
- **FR-003 (Feature schema, series decoding & timestamps)**: `ConditionalSHAPIQ` MUST preserve exact model feature columns (including `_level_skforecast` when present in `feature_name_` / `feature_names_in_` or `X.columns`), decode ordinal series codes via `SkforecastAdapter.forecaster.encoding_mapping_` when available, and extract `timestamps` from `time_col`, `DatetimeIndex`, non-series `MultiIndex` level, or `X.index`.
- **FR-004 (Batched explanation & subsetting)**: `ConditionalSHAPIQ.explain(X, *, mask=None, feature_names=None, budget=None, n_jobs=None)` MUST compute interactions via `explain_X` (supporting `n_jobs`), support boolean row masking while preserving aligned `series_ids`/`timestamps`, and guard degenerate single-leaf tree `TypeError`s with a clear `ValueError`. `explain_instance`, `explain_per_series`, and `global_interactions` MUST also be provided.
- **FR-005 (`InteractionValuesResult`)**: Dataclass extending `BaseResult` in `xeries.core.types` storing `feature_names`, `index`, `max_order`, `min_order`, `base_values`, `main_effects`, `interaction_values: dict[tuple[int, ...], NDArray[np.floating[Any]]]`, `data`, `series_ids`, `timestamps`, and `metadata`. MUST provide `pairwise_matrix`, `get_interaction`, `top_interactions`, `by_series`, `local_interactions`, `slice_regime`, `to_dataframe`, `to_dict`, `from_dict`, `save`, and `load`.
- **FR-006 (Zero-`shapiq` serialization)**: `InteractionValuesResult.save` / `load` (`.npz` archive with JSON metadata + numpy arrays) and `to_dict` / `from_dict` MUST use only Python stdlib + `numpy`/`pandas` with zero `shapiq` import.
- **FR-007 (Matplotlib interaction plots)**: `xeries.visualization.interaction_plots` MUST provide `plot_interaction_heatmap`, `plot_interaction_bar`, `plot_interaction_network`, and `plot_transient_interactions`, using `matplotlib` only (no `shapiq` or `networkx` dependency), accepting `ax=None`, returning `(Figure, Axes)`, never calling `plt.show()`, and never mutating inputs.
- **FR-008 (Public re-exports & typing)**: All new public classes and functions MUST carry complete type annotations (`from __future__ import annotations`) and be re-exported from `xeries.core`, `xeries.importance`, `xeries.visualization`, and top-level `xeries.__all__`.

### Key Entities

- **`ConditionalSHAPIQ`**: Attribution explainer wrapping `shapiq.TreeExplainer` and `shapiq.TabularExplainer` with multi-series awareness, adapter unwrapping, and explicit RNG seeding.
- **`InteractionValuesResult`**: Self-contained, serializable result container for order-1 main effects and order-2..`max_order` Shapley interaction trajectories indexed by sample, series, and timestamp.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Exact `k-SII` efficiency holds ($\max |\hat{y} - (\phi_0 + \sum_i \phi_i + \sum_{i<j} \phi_{ij})| < 10^{-6}$) on tree ensembles including `SkforecastAdapter`-wrapped 7-feature multi-series models with `_level_skforecast`.
- **SC-002**: `TabularExplainer` path is 100% deterministic under fixed `random_state` and works with both `background_strategy="series"` and `"global"`.
- **SC-003**: `InteractionValuesResult.save`/`load` and `to_dict`/`from_dict` roundtrip losslessly when `shapiq` is unavailable.
- **SC-004**: `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` all exit `0`.

## Assumptions

- `shapiq>=1.0` (tested against `1.4.1`) remains an optional extra (`xeries[shapiq]`), NEVER a required core runtime dependency.
- `lightgbm` is NOT added as a runtime dependency of `xeries`; unit tests use `scikit-learn` tree ensembles (`RandomForestRegressor`, `ExtraTreesRegressor`, `DecisionTreeRegressor`) and `skforecast` (already in `dev`).
- Paper-specific evaluation metrics (onset-vs-lagged decay ratio, sign agreement, unsigned `|v| > tau` control-C FPR) live in `xeries-bench` (`specs/009-interaction-benchmark`), not in `xeries`.
- Scaler-aware `inverse_transform` on `InteractionValuesResult` and `SHAPResult` will be added in follow-up spec `specs/016-scaler-aware-attributions`.
