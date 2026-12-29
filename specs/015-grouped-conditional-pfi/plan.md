# Implementation Plan: Grouped Conditional Permutation Importance (`xeries.importance.permutation`)

**Branch**: `feat/015-grouped-conditional-pfi` | **Date**: 2026-12-29 | **Spec**: [spec.md](./spec.md)
**Home repo**: xeries
**Input**: Feature specification from `/specs/015-grouped-conditional-pfi/spec.md`

## Summary

Extend `ConditionalPermutationImportance` (`specs/003`) and `BasePartitioner`/`TreePartitioner` (`specs/002`) with backward-compatible grouped-feature conditional permutation (`feature_groups: Mapping[str, Sequence[str]] | None = None`) for correlated lag/covariate groups (P4), add optional `feature_groups` metadata to `FeatureImportanceResult`, and fix the pre-existing `metric="r2"` sign-direction and `random_state=0` falsy bugs.

## Technical Context

**Language/Version**: Python >=3.11.
**Primary Dependencies**: Core `numpy`, `pandas`, `scikit-learn`, `joblib` (no new dependencies).
**Storage**: N/A (pure in-process computation).
**Testing**: `pytest` — dedicated failing contract tests in `tests/unit/test_grouped_permutation.py` committed before implementation (Principle III).
**Target Platform**: Library; Linux / macOS / Windows; CPU-only.
**Project Type**: Single-project Python library (`src/xeries/`).
**Performance Goals**: Joint row-index permutation reuses one shuffled index array per subgroup across all columns in a group; parallelizes across groups via `joblib.Parallel`.
**Constraints**: 100% backward-compatible with existing single-feature callers; explicit `np.random.SeedSequence` + `default_rng` seeding.
**Scale/Scope**: Global multi-series forecasting matrices with grouped lag/exogenous columns.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Reference: `.specify/memory/constitution.md` (v1.3.0).

| Principle | Gate question | Verdict (Pass / Needs justification / N/A) | Notes |
| --- | --- | --- | --- |
| I. Specs before code | Does this feature have a `spec.md` authored before any implementation commit? For Backfilled items, is the "Backfilled from implementation" banner present? | Pass | `specs/015-grouped-conditional-pfi/{spec.md, plan.md, tasks.md}` are authored and committed before any test/implementation commit; roadmap row `015-grouped-conditional-pfi` is queued in `xeries-governance` `feat/roadmap-v1.4.0`. |
| II. Agent-agnosticism | Does this plan avoid introducing agent-specific constructs (Copilot-only / Cursor-only prompts) in `src/`, `tests/`, or `docs/`? Shim-only additions are fine and live in per-agent directories of the consumer repo. | Pass | Pure library Python, tests, and docs only. |
| III. Test-first for new contracts | Is there at least one failing contract test planned (or present, for backfills) for every new public symbol? | Pass | Failing contract tests in `tests/unit/test_grouped_permutation.py` are committed before implementation covering `feature_groups`, multi-column `TreePartitioner`, `r2` sign fix, `random_state=0` determinism, `explain_per_series`, and `FeatureImportanceResult.feature_groups`. |
| IV. Typed public surface | Are all new public symbols typed? Will `ty check src` and `ruff` pass? | Pass | All edited modules use `from __future__ import annotations` with complete type hints; verified via `ty check src` and `ruff`. |
| V. Reproducibility discipline (bench only) | If Home repo is `xeries-bench`: is there a single `uv run` entrypoint, explicit seeding, a pinned `xeries` dependency, and a <60s CI smoke test? | N/A | Home repo is `xeries`; explicit `SeedSequence` + `default_rng` seeding is still enforced. |
| Repo scope | Does this plan respect the Repo-scope table in the constitution? Specifically: are `lightgbm`, `shapiq`, notebook-heavy artefacts kept out of `xeries` runtime deps and confined to `xeries-bench` (or to `xeries`'s optional extras)? | Pass | Zero new runtime dependencies; benchmark harnesses for P4 live in `xeries-bench` (`specs/018`). |

## Project Structure

### Documentation (this feature)

```text
specs/015-grouped-conditional-pfi/
├── spec.md              # Feature specification
├── plan.md              # Implementation plan + Constitution Check
└── tasks.md             # Atomic task list
```

### Source Code (repository root)

```text
src/xeries/
├── core/
│   ├── base.py                    # BasePartitioner.fit / fit_get_groups accept str | Sequence[str]
│   └── types.py                   # FeatureImportanceResult.feature_groups field
├── partitioners/
│   ├── manual.py                  # ManualPartitioner.fit accepts str | Sequence[str]
│   └── tree.py                    # TreePartitioner multi-column group exclusion & multi-output tree
└── importance/
    └── permutation.py             # feature_groups, joint subgroup permutation, r2 sign fix, random_state=0 fix

tests/unit/
└── test_grouped_permutation.py    # Contract tests for spec 015
```

**Structure Decision**: Single-project library layout (`src/xeries/`, `tests/`).

## Design Details

1. **Multi-Column `TreePartitioner`**: Accepts `feature: str | Sequence[str]`. Drops all target columns from `X_tree`, resets `_encoder` per `fit()` call, falls back to a single group (`zeros`) if 0 numeric conditioning features remain, and standardizes columns of `X[target_cols]` when `len(target_cols) > 1` so `DecisionTreeRegressor` splits fairly across scales.
2. **Joint Subgroup Permutation**: `_conditional_permute_group(X, cols, groups, rng)` shuffles row indices `perm_idx = rng.permutation(idx)` once per subgroup and reindexes every column in `cols` by `perm_idx`, preserving exact intra-group covariance and dtypes.
3. **Metric Direction (`greater_is_better`)**: `greater_is_better: bool | None = None` on `ConditionalPermutationImportance.__init__` defaults to `True` when `metric == "r2"` and `False` otherwise. Delta is `baseline_score - score` if `greater_is_better` else `score - baseline_score`.
4. **Seed Discipline**: When `self.random_state is not None`, spawn independent `np.random.Generator` instances via `np.random.SeedSequence([self.random_state, item_idx, repeat])`, fixing `random_state=0` and ensuring full determinism across parallel workers.

## Complexity Tracking

No constitution violations; all gates pass.
