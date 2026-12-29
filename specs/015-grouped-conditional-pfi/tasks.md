---
description: "Task list for specs/015-grouped-conditional-pfi implementation"
---

# Tasks: Grouped Conditional Permutation Importance (`xeries.importance.permutation`)

**Input**: Design documents from `/specs/015-grouped-conditional-pfi/`
**Prerequisites**: `spec.md`, `plan.md`

**Tests**: Required per Constitution Principle III (failing contract tests MUST be committed before implementation).

## Phase 1: Setup & SDD Scaffolding

- [x] T001 Author `specs/015-grouped-conditional-pfi/{spec.md, plan.md, tasks.md}` with Constitution Check gate.
- [ ] T002 Update `specs/README.md` active queue with `015-grouped-conditional-pfi`.

---

## Phase 2: Failing Contract Tests (Principle III — Red Phase)

- [ ] T003 [US1/US2/US3] Author failing contract tests in `tests/unit/test_grouped_permutation.py` covering `feature_groups` joint permutation & intra-group correlation preservation, multi-column `TreePartitioner` exclusion & zero-conditioning fallback, `ManualPartitioner` multi-column compatibility, `explain_per_series(..., feature_groups=...)`, `FeatureImportanceResult.feature_groups` metadata, `metric="r2"` positive importance sign fix, `greater_is_better` override, `random_state=0` and `random_state=42` determinism, and validation errors.

---

## Phase 3: Implementation

- [ ] T004 [P] [US1] Extend `BasePartitioner` (`src/xeries/core/base.py`) and `ManualPartitioner` (`src/xeries/partitioners/manual.py`) to accept `feature: str | Sequence[str]`.
- [ ] T005 [P] [US1] Extend `TreePartitioner` (`src/xeries/partitioners/tree.py`) for multi-column group exclusion, standardized multi-output regression, encoder reset per `fit()`, and single-group fallback when no conditioning columns remain.
- [ ] T006 [P] [US1] Add optional `feature_groups: dict[str, list[str]] | None = None` to `FeatureImportanceResult` (`src/xeries/core/types.py`).
- [ ] T007 [US1/US2/US3] Implement `feature_groups`, joint subgroup row-index permutation, `greater_is_better` / `r2` sign correction, and `SeedSequence` (`random_state is not None`) determinism in `ConditionalPermutationImportance` (`src/xeries/importance/permutation.py`).

---

## Phase 4: Verification

- [ ] T008 Run `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, and `uv run mkdocs build --strict` — confirm all exit `0`.
