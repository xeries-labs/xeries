# Feature Specification: Scaler-Aware Attributions & Adapter-Unwrapped Conditional SHAP (`xeries.core.types`, `xeries.adapters`, `xeries.importance`)

**Feature Branch**: `feat/016-scaler-aware-attributions`
**Created**: 2026-12-29
**Status**: Active
**Home repo**: xeries
**Input**: User description: "Implement `specs/016-scaler-aware-attributions` (P4 + P6 1st-order SHAP baseline unblock): exact affine `inverse_transform` on `SHAPResult` and `InteractionValuesResult`, `BaseAdapter.get_series_transformers()`, and `ConditionalSHAP` adapter unwrapping + `_level_skforecast` preservation."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Exact Affine Inverse Transformation of SHAP & SHAP-IQ Attributions (Priority: P1)

A forecasting practitioner trains a global multi-series forecaster with per-series target scaling (`StandardScaler`, `MinMaxScaler`, or `RobustScaler` via `skforecast`'s `transformer_series`, as in P4 *Acta Universitatis Sapientiae, Informatica*, 2026 and P6 ICCCI 2026). Raw TreeSHAP and TreeSHAP-IQ values live in standardized target units $\hat{z}_{s,t}$, distorting cross-series attribution magnitudes when series differ in scale. The practitioner calls `result.inverse_transform(scalers)` (or `ConditionalSHAP(..., output_scale="original")` / `ConditionalSHAPIQ(..., output_scale="original")`) to back-transform attributions into original demand units $\hat{y}_{s,t}$ while preserving **exact additivity / k-SII efficiency**.

**Why this priority**: Solves P4's central scaling pitfall without falling into the naive `scaler.inverse_transform(shap_values)` trap (which erroneously adds the scaler intercept $b_s$ to every feature attribution and breaks SHAP additivity).

**Independent Test**: Fit a scaled global tree model (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, and a heterogeneous per-series dict `{A: StandardScaler(), B: MinMaxScaler()}`), compute `SHAPResult` and `InteractionValuesResult`, call `.inverse_transform(scalers)`, and assert (1) `shap_values` / `main_effects` / `interaction_values` scale by slope $s_s$ only (intercept NOT added), (2) `base_values` transforms by full affine map $s_s \phi_0 + b_s$, and (3) exact efficiency $|\phi_0^{(y)} + \sum_j \phi_j^{(y)} - \hat{y}_{\text{orig}}| < 10^{-6}$ (and likewise for k-SII with pairwise terms).

**Acceptance Scenarios**:

1. **Given** a `SHAPResult` from a model trained on scaled targets $z_s = (y_s - b_s) / s_s$, **When** `result.inverse_transform(scalers)` is called with `StandardScaler`, `MinMaxScaler`, `RobustScaler`, or a per-series dict, **Then** `new_shap == s_s * shap`, `new_base == s_s * base + b_s`, `scale_space == "original"`, and `new_base + new_shap.sum(axis=1)` equals $\hat{y}_{\text{orig}}$ within `1e-6`.
2. **Given** an `InteractionValuesResult` from `ConditionalSHAPIQ`, **When** `result.inverse_transform(scalers)` is called, **Then** `main_effects` and every array in `interaction_values` scale by $s_s$ only, `base_values` scales by $s_s \phi_0 + b_s$, and k-SII efficiency holds in original target units within `1e-6`.
3. **Given** a non-affine transformer (e.g. `FunctionTransformer(np.log1p, inverse_func=np.expm1)`), **When** `inverse_transform(scaler)` is called with `verify_affine=True`, **Then** a clear `ValueError` is raised.

---

### User Story 2 - Adapter-Unwrapped `ConditionalSHAP` with `_level_skforecast` Preservation (Priority: P1)

A practitioner (and `xeries-bench` `specs/009-interaction-benchmark` running P6's 1st-order SHAP baseline) passes a `SkforecastAdapter` (with 7 features: `lag_1, lag_2, lag_7, _level_skforecast, promo_a, promo_b, weekend` and `transformer_series=StandardScaler()`) or `SklearnAdapter` directly to `ConditionalSHAP(adapter, X_train)`. `ConditionalSHAP` MUST unwrap the underlying tree estimator via `get_underlying_model()` so `TreeExplainer` is selected (instead of silently falling back to `KernelExplainer`), preserve `_level_skforecast` when it is in `raw_model.feature_name_` / `feature_names_in_`, decode ordinal series IDs, and optionally auto-apply `adapter.get_series_transformers()` when `output_scale="original"`.

**Why this priority**: Unblocks P6's 1st-order SHAP baseline on the exact 7-feature `skforecast` model and makes `ConditionalSHAP` consistent with `ConditionalSHAPIQ` (`specs/008`).

**Independent Test**: Fit a 7-feature `ForecasterRecursiveMultiSeries(estimator=RandomForestRegressor(...), lags=[1, 2, 7], encoding="ordinal", transformer_series=StandardScaler())`, wrap with `from_skforecast`, run `ConditionalSHAP(adapter, X_train, output_scale="original").explain(X_train.iloc[:15])`, and assert `explainer._is_batch_capable is True` (`TreeExplainer` used, NOT `KernelExplainer`), `result.feature_names == list(X_train.columns)` (including `_level_skforecast`), decoded `series_ids`, and exact additivity in original unscaled demand units (`|base + sum(shap) - y_hat_orig| < 1e-6`).

**Acceptance Scenarios**:

1. **Given** a tree model wrapped in `SklearnAdapter` or `SkforecastAdapter`, **When** `ConditionalSHAP(adapter, X_train, explainer_type="auto")` initializes, **Then** `TreeExplainer` is selected (not `KernelExplainer`).
2. **Given** a 7-feature `skforecast` training matrix with `_level_skforecast`, **When** `ConditionalSHAP(adapter, X_train).explain(X)` runs, **Then** `_level_skforecast` is preserved in `result.feature_names` matching `raw_model.feature_names_in_` / `feature_name_`.
3. **Given** `output_scale="original"` on `ConditionalSHAP` or `ConditionalSHAPIQ` with a scaled `SkforecastAdapter`, **When** `explain()` runs, **Then** `adapter.get_series_transformers()` is automatically extracted and applied.

---

### Edge Cases

- **Non-affine transformer**: `inverse_transform` with `verify_affine=True` (default) MUST raise `ValueError` for nonlinear transformers (e.g. log/exp, `PowerTransformer`, `QuantileTransformer`).
- **Per-series scaler dict missing a series ID (and no `_unknown_level` fallback)**: MUST raise `KeyError` naming the missing series ID.
- **Per-series scaler dict when `series_ids is None`**: MUST raise `ValueError`.
- **`output_scale="original"` when no scalers were supplied and adapter has no `transformer_series_`**: MUST raise `ValueError`.
- **Non-mutating contract**: Calling `result.inverse_transform(scalers)` MUST NOT mutate the original `SHAPResult` or `InteractionValuesResult`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Affine parameter extraction)**: A shared internal helper MUST extract exact affine inverse parameters $(s_s, b_s)$ for any fitted affine 1D sklearn transformer (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, etc.) by probing `inverse_transform`, verifying linearity when `verify_affine=True` and raising `ValueError` on non-affine transformers.
- **FR-002 (`SHAPResult.inverse_transform`)**: `SHAPResult` MUST expose `scale_space: Literal["model", "original"] = "model"` and non-mutating `inverse_transform(scalers: Mapping[Any, Any] | Any, *, verify_affine: bool = True) -> SHAPResult` applying slope-only scaling ($s_s$) to `shap_values` and full affine scaling ($s_s \phi_0 + b_s$) to `base_values`.
- **FR-003 (`InteractionValuesResult.inverse_transform`)**: `InteractionValuesResult` MUST expose non-mutating `inverse_transform(scalers: Mapping[Any, Any] | Any, *, verify_affine: bool = True) -> InteractionValuesResult` applying slope-only scaling ($s_s$) to `main_effects` and every entry of `interaction_values`, and full affine scaling ($s_s \phi_0 + b_s$) to `base_values`, recording `metadata["scale_space"] = "original"`.
- **FR-004 (`BaseAdapter.get_series_transformers`)**: `BaseAdapter` MUST provide `get_series_transformers(self) -> dict[Any, Any]` returning `{}` by default; `SkforecastAdapter` MUST override it to expose fitted `forecaster.transformer_series_` keyed by both decoded series names and ordinal codes (via `encoding_mapping_`), plus `_unknown_level` if present.
- **FR-005 (`ConditionalSHAP` adapter unwrapping, feature preservation & `output_scale`)**: `ConditionalSHAP` MUST unwrap `BaseAdapter` via `get_underlying_model()`, preserve exact model input columns (`feature_name_` / `feature_names_in_`, including `_level_skforecast`), decode ordinal series codes when wrapping `SkforecastAdapter`, and accept optional `series_scalers: Mapping[Any, Any] | Any | None = None` and `output_scale: Literal["model", "original"] = "model"` (auto-extracting `adapter.get_series_transformers()` when omitted).
- **FR-006 (`ConditionalSHAPIQ` `output_scale` parity)**: `ConditionalSHAPIQ` MUST also accept optional `series_scalers: Mapping[Any, Any] | Any | None = None` and `output_scale: Literal["model", "original"] = "model"` with automatic `adapter.get_series_transformers()` extraction.

### Key Entities

- **`SHAPResult.inverse_transform`**: Exact affine back-transformation into original target units.
- **`InteractionValuesResult.inverse_transform`**: Exact affine back-transformation preserving k-SII efficiency in original target units.
- **`SkforecastAdapter.get_series_transformers`**: Exposes fitted per-series target transformers keyed by series name and ordinal code.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Exact additivity holds (`max |base_orig + sum(shap_orig) - y_hat_orig| < 1e-6`) across `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and mixed per-series scaler dicts.
- **SC-002**: Exact k-SII efficiency holds (`max |base_orig + sum(main_orig) + sum(inter_orig) - y_hat_orig| < 1e-6`) on `InteractionValuesResult.inverse_transform`.
- **SC-003**: `ConditionalSHAP` on a 7-feature scaled `SkforecastAdapter` selects `TreeExplainer`, preserves `_level_skforecast`, and passes exact additivity in original units.
- **SC-004**: `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` all exit `0`.

## Assumptions

- 100% backward-compatible: `output_scale="model"` is the default on both `ConditionalSHAP` and `ConditionalSHAPIQ`, and existing `SHAPResult`/`InteractionValuesResult` construction is unchanged.
- Zero new runtime dependencies are introduced.
