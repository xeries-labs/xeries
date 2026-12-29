# Implementation Plan: Scaler-Aware Attributions & Adapter-Unwrapped Conditional SHAP

**Branch**: `feat/016-scaler-aware-attributions` | **Date**: 2026-12-29 | **Spec**: [spec.md](./spec.md)
**Home repo**: xeries
**Input**: Feature specification from `/specs/016-scaler-aware-attributions/spec.md`

## Summary

Implement exact affine inverse-scaling (`inverse_transform`) on `SHAPResult` and `InteractionValuesResult` (slope-only $s_s$ on additive attributions, full affine $s_s \phi_0 + b_s$ on `base_values`), add `get_series_transformers()` on `BaseAdapter`/`SkforecastAdapter`, fix `ConditionalSHAP` to unwrap `BaseAdapter` via `get_underlying_model()` and preserve exact model input columns (`_level_skforecast`) for P6's 1st-order SHAP baseline, and add optional `series_scalers` + `output_scale="model"|"original"` to `ConditionalSHAP` and `ConditionalSHAPIQ`.

## Technical Context

**Language/Version**: Python >=3.11.
**Primary Dependencies**: Core `numpy`, `pandas`, `scikit-learn`, `shap`; optional `skforecast`, `shapiq` (no new dependencies).
**Storage**: N/A (pure in-process computation; `scale_space` preserved in `InteractionValuesResult.metadata`).
**Testing**: `pytest` — dedicated failing contract tests in `tests/unit/test_scaler_aware_attributions.py` committed before implementation (Principle III).
**Target Platform**: Library; Linux / macOS / Windows; CPU-only.
**Project Type**: Single-project Python library (`src/xeries/`).
**Performance Goals**: $O(n_{\text{samples}} \cdot n_{\text{features}})$ vectorized NumPy scaling; 3-point affine probe runs once per unique series scaler.
**Constraints**: Non-mutating `inverse_transform`; strict linearity verification rejecting non-affine transformers; 100% backward-compatible default `output_scale="model"`.
**Scale/Scope**: Global multi-series tree/tabular forecasters with per-series `StandardScaler`/`MinMaxScaler`/`RobustScaler`.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Reference: `.specify/memory/constitution.md` (v1.3.0).

| Principle | Gate question | Verdict (Pass / Needs justification / N/A) | Notes |
| --- | --- | --- | --- |
| I. Specs before code | Does this feature have a `spec.md` authored before any implementation commit? For Backfilled items, is the "Backfilled from implementation" banner present? | Pass | `specs/016-scaler-aware-attributions/{spec.md, plan.md, tasks.md}` committed before tests/implementation; roadmap row `016-scaler-aware-attributions` queued in `xeries-governance` `feat/roadmap-v1.4.0`. |
| II. Agent-agnosticism | Does this plan avoid introducing agent-specific constructs (Copilot-only / Cursor-only prompts) in `src/`, `tests/`, or `docs/`? Shim-only additions are fine and live in per-agent directories of the consumer repo. | Pass | Standard Python/Markdown only. |
| III. Test-first for new contracts | Is there at least one failing contract test planned (or present, for backfills) for every new public symbol? | Pass | Failing contract tests in `tests/unit/test_scaler_aware_attributions.py` cover `SHAPResult.inverse_transform`, `InteractionValuesResult.inverse_transform`, `SkforecastAdapter.get_series_transformers`, and adapter-unwrapped 7-feature `ConditionalSHAP` + `output_scale="original"`. |
| IV. Typed public surface | Are all new public symbols typed? Will `ty check src` and `ruff` pass? | Pass | All edited modules use `from __future__ import annotations` with full type hints; verified via `ty check src` and `ruff`. |
| V. Reproducibility discipline (bench only) | If Home repo is `xeries-bench`: is there a single `uv run` entrypoint, explicit seeding, a pinned `xeries` dependency, and a <60s CI smoke test? | N/A | Home repo is `xeries`. |
| Repo scope | Does this plan respect the Repo-scope table in the constitution? Specifically: are `lightgbm`, `shapiq`, notebook-heavy artefacts kept out of `xeries` runtime deps and confined to `xeries-bench` (or to `xeries`'s optional extras)? | Pass | Zero new runtime dependencies; `shapiq` remains optional/lazy. |

## Project Structure

### Documentation (this feature)

```text
specs/016-scaler-aware-attributions/
├── spec.md              # Feature specification
├── plan.md              # Implementation plan + Constitution Check
└── tasks.md             # Atomic task list
```

### Source Code (repository root)

```text
src/xeries/
├── adapters/
│   ├── base.py                 # BaseAdapter.get_series_transformers()
│   └── skforecast.py           # SkforecastAdapter.get_series_transformers()
├── core/
│   └── types.py                # _extract_affine_params, SHAPResult.inverse_transform, InteractionValuesResult.inverse_transform
└── importance/
    ├── shap.py                 # Adapter unwrapping, _level_skforecast preservation, series decoding, series_scalers & output_scale
    └── shapiq.py               # series_scalers & output_scale="original" support

tests/unit/
└── test_scaler_aware_attributions.py   # Contract tests for spec 016
```

**Structure Decision**: Single-project library layout (`src/xeries/`, `tests/`).

## Design Details

1. **Exact Affine Extraction**: For any fitted 1D sklearn scaler $T_s$, probe $T_s^{-1}$ at $z \in \{-1, 0, 1, 2\}$. Let $b_s = T_s^{-1}(0)$ and $s_s = T_s^{-1}(1) - b_s$. Linearity holds iff $|(T_s^{-1}(2) - T_s^{-1}(1)) - s_s| \le \epsilon$ and $|(T_s^{-1}(0) - T_s^{-1}(-1)) - s_s| \le \epsilon$ with $\epsilon = 10^{-6} \max(1, |s_s|, |T_s^{-1}(2)|)$. This works uniformly for `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, and custom affine scalers without hard-coding scaler-specific private attributes, while strictly rejecting nonlinear transformers.
2. **Additivity & k-SII Efficiency**:
   - `SHAPResult`: $\phi_0^{(y)} = s_s \phi_0^{(z)} + b_s$, $\phi_j^{(y)} = s_s \phi_j^{(z)}$.
   - `InteractionValuesResult`: $\phi_0^{(y)} = s_s \phi_0^{(z)} + b_s$, $\phi_j^{(y)} = s_s \phi_j^{(z)}$, $\phi_S^{(y)} = s_s \phi_S^{(z)}$ for all $|S| \ge 2$.
3. **Adapter Unwrapping in `ConditionalSHAP`**: Unwrap `BaseAdapter` via `get_underlying_model()` so `TreeExplainer` is auto-detected for `SkforecastAdapter`/`SklearnAdapter` tree models; honor `feature_name_` / `feature_names_in_` so `_level_skforecast` is kept when the estimator was fitted on it; decode ordinal series codes via `encoding_mapping_`.

## Complexity Tracking

No constitution violations; all gates pass.
