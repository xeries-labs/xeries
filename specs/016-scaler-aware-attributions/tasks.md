---
description: "Task list for specs/016-scaler-aware-attributions implementation"
---

# Tasks: Scaler-Aware Attributions & Adapter-Unwrapped Conditional SHAP

**Input**: Design documents from `/specs/016-scaler-aware-attributions/`
**Prerequisites**: `spec.md`, `plan.md`

**Tests**: Required per Constitution Principle III (failing contract tests MUST be committed before implementation).

## Phase 1: Setup & SDD Scaffolding

- [x] T001 Author `specs/016-scaler-aware-attributions/{spec.md, plan.md, tasks.md}` with Constitution Check gate.
- [x] T002 Update `specs/README.md` active queue with `016-scaler-aware-attributions`.

---

## Phase 2: Failing Contract Tests (Principle III — Red Phase)

- [x] T003 [US1/US2] Author failing contract tests in `tests/unit/test_scaler_aware_attributions.py` covering `SHAPResult.inverse_transform` and `InteractionValuesResult.inverse_transform` across `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and mixed per-series dicts (slope-only attributions, full affine base values, exact efficiency `< 1e-6`, non-mutating, non-affine `ValueError`), `BaseAdapter.get_series_transformers` / `SkforecastAdapter.get_series_transformers`, and `ConditionalSHAP` / `ConditionalSHAPIQ` adapter unwrapping, `_level_skforecast` preservation, and `output_scale="original"` on a 7-feature scaled `skforecast` model.

---

## Phase 3: Implementation

- [x] T004 [P] [US1] Add `get_series_transformers()` to `BaseAdapter` (`src/xeries/adapters/base.py`) and `SkforecastAdapter` (`src/xeries/adapters/skforecast.py`).
- [x] T005 [P] [US1] Add `_extract_affine_params`, `_resolve_row_affine_params`, `SHAPResult.inverse_transform`, and `InteractionValuesResult.inverse_transform` in `src/xeries/core/types.py`.
- [x] T006 [US2] Update `ConditionalSHAP` (`src/xeries/importance/shap.py`) to unwrap `BaseAdapter` via `get_underlying_model()`, preserve `_level_skforecast` / `feature_name_` / `feature_names_in_`, decode ordinal series IDs, and support `series_scalers` + `output_scale="model"|"original"`.
- [x] T007 [US2] Update `ConditionalSHAPIQ` (`src/xeries/importance/shapiq.py`) to support `series_scalers` + `output_scale="model"|"original"`.

---

## Phase 4: Verification

- [x] T008 Run `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` — confirm all exit `0`.
