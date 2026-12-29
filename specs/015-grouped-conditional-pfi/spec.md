# Feature Specification: Grouped Conditional Permutation Importance (`xeries.importance.permutation`)

**Feature Branch**: `feat/015-grouped-conditional-pfi`
**Created**: 2026-12-29
**Status**: Active
**Home repo**: xeries
**Input**: User description: "Implement `specs/015-grouped-conditional-pfi` (P4) adding `feature_groups` joint conditional permutation to `ConditionalPermutationImportance`, multi-column conditioning to `TreePartitioner`/`BasePartitioner`, and fixing the `r2` sign-inversion and `random_state=0` bugs."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Joint Conditional Permutation for Correlated Feature Groups (Priority: P1)

A forecasting practitioner trains a global multi-series model with strongly collinear lag features (`lag_1`, `lag_2`, `lag_3`, `lag_4`) alongside exogenous features (`holiday`, `weather`) and a series identifier (`_level_skforecast`). Permuting `lag_1` alone lets the model rely on `lag_2..lag_4`, deflating lag importance (as demonstrated in P4: *Towards Explainable Decision Support in Demand Forecasting: Global Feature Importance for Multi-Series Tree-Based Models*, Acta Univ. Sapientiae, Informatica, 2026). The practitioner passes `feature_groups={"lags": ["lag_1", "lag_2", "lag_3", "lag_4"], "holiday": ["holiday"], "weather": ["weather"]}` to `ConditionalPermutationImportance.explain()` to permute each group jointly within conditional subgroups learned from all features *outside* the group.

**Why this priority**: Core P4 methodological capability solving lag-collinearity distortion while preserving conditional subgroup structure.

**Independent Test**: Fit a regressor on synthetic data where `lag_1` and `lag_2` are highly correlated (`r > 0.95`) and drive `y`; run `explainer.explain(X, y, feature_groups={"lags": ["lag_1", "lag_2"], "noise": ["noise"]})`. Assert `result.feature_names == ["lags", "noise"]`, `result.method == "grouped_conditional_permutation"`, `result.feature_groups == {"lags": ["lag_1", "lag_2"], "noise": ["noise"]}`, intra-group correlation `corr(lag_1, lag_2)` is preserved bit-for-bit during permutation, `TreePartitioner` drops all group columns from its conditioning set, and `"lags"` ranks strictly above `"noise"`.

**Acceptance Scenarios**:

1. **Given** `feature_groups={"lags": ["lag_1", "lag_2"], "exog": ["exog"]}`, **When** `ConditionalPermutationImportance.explain(X, y, feature_groups=...)` runs, **Then** all columns in `"lags"` are permuted together using a single shared row permutation per conditional subgroup, preserving within-group joint structure.
2. **Given** `strategy="auto"` and a multi-column group `G`, **When** `TreePartitioner.fit(X, G)` builds subgroups, **Then** every column in `G` is excluded from the tree's predictor matrix `X_tree` so no group member leaks into the conditioning partition.
3. **Given** `result = explainer.explain(X, y, feature_groups=...)`, **Then** `result.feature_groups` stores the normalized `dict[str, list[str]]` mapping and `result.method == "grouped_conditional_permutation"`.

---

### User Story 2 - Per-Series Grouped Permutation Importance (Priority: P2)

A practitioner wants grouped permutation importance computed separately for each time series via `explain_per_series(X, y, series_col=..., feature_groups=...)` so heterogeneous lag-group vs. exogenous-group effects can be inspected per series.

**Why this priority**: Connects P4's grouped permutation directly with P5's per-series conditional workflow.

**Independent Test**: Call `explainer.explain_per_series(X, y, series_col="level", feature_groups={"lags": ["lag_1", "lag_2"], "exog": ["exog"]})` and assert each returned `FeatureImportanceResult` has `feature_names == ["lags", "exog"]`, `method == "per_series_grouped_permutation"`, and `feature_groups` populated.

**Acceptance Scenarios**:

1. **Given** a multi-series DataFrame and `feature_groups`, **When** `explain_per_series` runs, **Then** each series gets an independent `FeatureImportanceResult` with joint within-series group permutations.

---

### User Story 3 - Correct `r2` Sign Direction and `random_state=0` Determinism (Priority: P1)

A practitioner uses `metric="r2"` (as in P4) or `random_state=0`. Higher importance MUST always mean greater performance degradation (positive importance for informative features under `metric="r2"`), and `random_state=0` MUST be deterministic rather than treated as `None`.

**Why this priority**: Fixes two correctness bugs in `permutation.py` that directly break P4 (`scoring="r2"`) and reproducible seeding (`random_state=0`).

**Independent Test**: Run `ConditionalPermutationImportance(model, metric="r2", random_state=0).explain(X, y)` twice and assert (1) informative features have strictly positive importance (`baseline_r2 - permuted_r2 > 0`), and (2) both runs return identical `importances`, `std`, and `permuted_scores` (also verified for `random_state=42`).

**Acceptance Scenarios**:

1. **Given** `metric="r2"` and an informative feature, **When** `explain` or `explain_per_series` runs, **Then** importance equals `baseline_score - permuted_score` (> 0).
2. **Given** `random_state=0`, **When** `explain` or `explain_per_series` is called twice, **Then** results are bit-for-bit identical.

---

### Edge Cases

- **Both `features` and `feature_groups` supplied**: MUST raise `ValueError`.
- **Empty `feature_groups` dict or group with empty column list**: MUST raise `ValueError`.
- **Group referencing column not in `X.columns`**: MUST raise `ValueError` naming the missing column(s).
- **Group containing ALL numeric columns of `X` (zero conditioning columns remaining)**: `TreePartitioner` MUST gracefully return a single group (`np.zeros(len(X), dtype=np.intp)`, `n_groups == 1`) rather than crashing `DecisionTreeRegressor.fit`.
- **Custom higher-is-better callable metric**: Optional `greater_is_better: bool | None = None` constructor parameter overrides auto-detection (`True` for `"r2"`, `False` for loss metrics and callables by default).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Multi-column partitioner contract)**: `BasePartitioner.fit` and `BasePartitioner.fit_get_groups` MUST accept `feature: str | Sequence[str]`. `ManualPartitioner.fit` MUST accept `str | Sequence[str]`. `TreePartitioner.fit` MUST exclude ALL columns in `feature` from `X_tree`, fit a standardized multi-output `DecisionTreeRegressor` when `len(cols) > 1`, and fall back to a single group if no conditioning columns remain.
- **FR-002 (`feature_groups` on `ConditionalPermutationImportance`)**: Both `explain()` and `explain_per_series()` MUST accept `feature_groups: Mapping[str, Sequence[str]] | None = None`, validate mutual exclusion with `features` and column existence, and jointly permute all columns in each group using a single shared row-index permutation within each conditional subgroup (or within each series for `explain_per_series`).
- **FR-003 (Typed result metadata)**: `FeatureImportanceResult` MUST expose `feature_groups: dict[str, list[str]] | None = None` (default `None` for full backward compatibility). Grouped runs MUST set `method="grouped_conditional_permutation"` (in `explain`) or `"per_series_grouped_permutation"` (in `explain_per_series`).
- **FR-004 (`r2` sign correction)**: `ConditionalPermutationImportance` MUST invert the delta (`baseline_score - score`) whenever `greater_is_better` resolves to `True` (automatically `True` for `metric="r2"`, `False` for `"mse"`, `"mae"`, `"rmse"`, and default callables; overridable via `greater_is_better: bool | None = None`).
- **FR-005 (`random_state=0` determinism)**: Seed generation MUST check `self.random_state is not None` (never truthiness) and derive per-(item, repeat) `np.random.default_rng` generators via `np.random.SeedSequence`.

### Key Entities

- **`ConditionalPermutationImportance`**: Extended with `feature_groups` and `greater_is_better` plus fixed `r2` sign and `random_state=0` handling.
- **`TreePartitioner` / `BasePartitioner`**: Extended to condition on multi-column feature groups with complete group exclusion.
- **`FeatureImportanceResult`**: Extended with optional `feature_groups: dict[str, list[str]] | None = None`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Within-group row-index permutation preserves intra-group feature correlation bit-for-bit while permuting strictly inside conditional subgroups.
- **SC-002**: `metric="r2"` produces positive importance (`baseline - permuted > 0`) for informative features in both `explain()` and `explain_per_series()`.
- **SC-003**: `random_state=0` and `random_state=42` produce bit-for-bit identical results across repeated calls.
- **SC-004**: `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` all exit `0`.

## Assumptions

- Fully backward-compatible with `specs/002-partitioners` and `specs/003-conditional-permutation-importance`: omitting `feature_groups` preserves existing API signatures and single-feature behavior (apart from the `r2` sign and `random_state=0` bug fixes).
- No new runtime dependencies are introduced.
