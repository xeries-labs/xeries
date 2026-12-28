# AGENTS.md — src/

Overrides for library code under `src/xeries/`. Root [`AGENTS.md`](../AGENTS.md) still applies.

## Always

- Treat names exported from [`src/xeries/__init__.py`](xeries/__init__.py) as the public surface. Anything not listed there is internal.
- Consult the matching spec in `specs/` before changing a public contract. The module-to-spec map lives in [`README.md`](../README.md).
- Annotate every public parameter and return type. `uv run ty check src` must pass.
- For a new public symbol, commit a failing contract test before the implementation.
- Put `from __future__ import annotations` at the top of every module.
- Keep framework-specific adapters in `src/xeries/adapters/`. Optional backends stay behind extras.
- Keep matplotlib helpers in `src/xeries/visualization/`. HTML reports belong in `xeries-dashboard`.
- Done when public signatures match the spec, types check, and the contract test covers the new symbol.

## Ask first

- New optional imports or extras (`skforecast`, `shapiq`, `causal-learn`, `u8darts`).
- Renames or removals of public symbols.
- Changes that alter result dataclass fields consumed by `xeries-bench` or `xeries-dashboard`.

## Never

- Add `lightgbm`, `catboost`, or other heavy GBMs as runtime dependencies.
- Put Cursor-only or Copilot-only comments in this tree.
- Edit generated files under `__pycache__/`.
- Train forecasting models or run SHAP-IQ benchmarks here. Those belong in `xeries-bench`.
- Commit notebook outputs or large arrays next to library modules.
- Change `__init__.py` exports without updating the matching spec and contract test.
