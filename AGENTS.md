# AGENTS.md — xeries

This repo is the `xeries` library. Follow [`.specify/memory/constitution.md`](.specify/memory/constitution.md). If this file disagrees with CI, hooks, or the constitution, those win.

## Commands

```bash
git submodule update --init --recursive
uv sync --dev
uv run ruff format src tests
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src
uv run pytest tests -v --cov=xeries --cov-report=xml -m "not slow and not integration"
uv run pytest tests -v -m "integration" --tb=short
uv run pytest tests/test_notebooks.py -v -m "notebook and not slow" --tb=short
uv run pytest tests/test_notebooks.py -v -m "notebook and slow" --tb=short
uv run pytest
uv sync --group docs
uv run mkdocs build --strict
```

CI jobs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Integration CI also runs `uv pip install skforecast` after `uv sync --dev`. Docs publish uses `uv run mkdocs build`. Local verification before a PR also runs `uv run mkdocs build --strict`. Pre-commit runs `uv run ty check src tests`.

## Always

- Trace `src/`, `tests/`, and `docs/` changes to `specs/NNN-<slug>/`, or cite the Backfilled spec for a mechanical refactor that keeps the public surface.
- For a new public symbol: failing contract test first, then implementation; type every parameter and return.
- Keep `shapiq` an optional extra (`xeries[shapiq]`).
- Keep agent-specific files under `.github/` or `.cursor/`.
- When editing `src/`, `tests/`, or `specs/`, also follow that directory's `AGENTS.md`.
- For a new `plan.md`, complete the Constitution Check table before implementation.
- Done when the commands above pass and the change matches the linked spec or issue.

## Ask first

- New public symbols, extras, or dependency changes.
- Edits to `.github/workflows/`, coverage settings, or pytest markers.
- Governance submodule bumps.
- Work that also changes `xeries-bench` or `xeries-dashboard`.

## Never

- Commit secrets, `.env` files, or credentials. Keep them out of git.
- Edit `.specify/`. Change `xeries-governance`, then bump the pin as in [`docs/contributing-sdd.md`](docs/contributing-sdd.md).
- Commit `site/`, caches, large data, parquet/feather/npz/h5, or rendered notebooks with large embedded figures.
- Add `lightgbm`, `catboost`, or other heavy GBMs as runtime deps. Those live in `xeries-bench`.
- Put forecasting-model training, SHAP-IQ benchmarks, or HTML dashboards in this repo.

## Pointers

- Spec, plan, tasks, slash commands, constitution check: [`docs/contributing-sdd.md`](docs/contributing-sdd.md) when authoring or implementing a feature.
- Layout and public modules: [`README.md`](README.md) and [`specs/README.md`](specs/README.md) when you need the map.
- Repo-scope questions: constitution § Repo scope.
- Reviewing a PR: [`docs/pr-walkthrough.md`](docs/pr-walkthrough.md). Comments stay advisory until [`docs/review-pilot.md`](docs/review-pilot.md) clears.
