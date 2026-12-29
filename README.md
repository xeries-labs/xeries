# xeries

[![CI](https://github.com/xeries-labs/xeries/actions/workflows/ci.yml/badge.svg)](https://github.com/xeries-labs/xeries/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/xeries.svg)](https://badge.fury.io/py/xeries)
[![Python versions](https://img.shields.io/pypi/pyversions/xeries.svg)](https://pypi.org/project/xeries/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19482748.svg)](https://doi.org/10.5281/zenodo.19482748)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Time Series eXplainability (XAI) for Forecasting**

**Project:** [xeries.tech](https://xeries.tech)  
**Documentation:** [docs.xeries.tech](https://docs.xeries.tech)

A Python library for conditional feature importance in multi-series forecasting. **xeries** ships conditional permutation importance, conditional SHAP, hierarchical rollup, and plots through one public API.

## Why xeries?

Explaining and interpreting multi-time series forecasts is challenging:

1. **Standard methods fail on series-dependent features**: Permutation importance and SHAP can create invalid data by pairing a lag from one series with a target from another.

2. **No unified explainability framework**: Most libraries offer a single method (e.g., SHAP only) with limited support for time-series-specific analysis.

3. **Lack of temporal and comparative insights**: Understanding performance across time windows, detecting significance, and comparing methods are difficult without custom tools.

**xeries** addresses these gaps with:
- **Conditional explanations** that permute or attribute features inside meaningful subgroups
- **Conditional SHAP** for local and global attributions on multi-series models
- **Hierarchical rollup** so the same explanation can be read at each level of a series hierarchy
- **Plots** for importance, SHAP, and hierarchy results
- **Adapters** for scikit-learn estimators and skforecast multi-series forecasters

## Features

### 📊 Current capability

- **Conditional Permutation Importance (cs-PFI)**: permute features only within meaningful subgroups
  - Auto-discover groups with a decision tree (`TreePartitioner`)
  - Define groups from domain knowledge (`ManualPartitioner`)
- **Conditional SHAP**: SHAP values with an explainer chosen from the model (`TreeExplainer`, `LinearExplainer`, `KernelExplainer`, or `DeepExplainer`)
- **SHAP-IQ (`ConditionalSHAPIQ`)**: exact TreeSHAP-IQ and model-agnostic `TabularExplainer` for pairwise, higher-order, and transient feature interactions (`xeries[shapiq]`)
- **Hierarchical rollup**: `HierarchicalExplainer` aggregates a base explanation up a series hierarchy
- **Plots**: bar, heatmap, per-series, SHAP-IQ interaction, and hierarchy figures from the result objects

### 🛣️ Not in this release

- **Feature Dropping**
- **Causal Feature Importance**

### 📡 Framework Adapters

- **scikit-learn**: Direct support for sklearn estimators
- **skforecast**: Seamless integration with multi-series forecasters (0.21+)
- **Custom Models**: Wrap any forecaster with the BaseAdapter

### 📈 Visualization

Ready-to-use plotting utilities for feature importance and temporal analysis.
- **Publication-ready plots**:
  - Feature importance bar charts
  - Heatmaps comparing multiple methods or conditions
  - Per-series and method-comparison plots
  - SHAP-IQ interaction heatmap, bar, network, and transient timeline plots
  - Hierarchy bar, violin, heatmap, summary, and tree plots
- **Jupyter integration**: works in notebooks

## Installation

```bash
pip install xeries
```

With UV:

```bash
uv add xeries
```

For skforecast integration:

```bash
pip install xeries[skforecast]
```

## Supported Explanation Methods

| Method | Status | Use Case | Notes |
|--------|--------|----------|-------|
| **Conditional Permutation Importance** | Available | Default choice; fast and interpretable | Auto or manual grouping |
| **Conditional SHAP** | Available | Local and global attributions | Explainer chosen from the model |
| **SHAP-IQ** | Available | Pairwise & transient feature interactions | `ConditionalSHAPIQ` via `xeries[shapiq]` |
| **Hierarchical rollup** | Available | Importance at each level of a series hierarchy | `HierarchicalExplainer` |
| **Plots** | Available | Bar, heatmap, SHAP, interaction, and hierarchy figures | `xeries.visualization` |
| **Feature Dropping** | Not in this release | Complementary to importance | |
| **Causal Feature Importance** | Not in this release | Treatment effects | |

## Quick Start

### Conditional Permutation Importance (Default)

```python
from sklearn.ensemble import RandomForestRegressor
from skforecast.recursive import ForecasterRecursiveMultiSeries

from xeries import ConditionalPermutationImportance
from xeries.adapters.skforecast import from_skforecast

# Train your multi-series forecaster (skforecast 0.21+)
forecaster = ForecasterRecursiveMultiSeries(
    estimator=RandomForestRegressor(n_estimators=100, random_state=42),
    lags=24,
)
forecaster.fit(series=your_data)

# Same `series` as fit() is required for create_train_X_y (pass here or to get_training_data)
adapter = from_skforecast(forecaster, series=your_data)
X, y = adapter.get_training_data()

# Compute conditional importance (automatic tree-based cs-PFI)
explainer = ConditionalPermutationImportance(
    model=adapter,
    metric='mse',
    strategy='auto',
    n_repeats=5,
    random_state=42,
)

result = explainer.explain(X, y, features=['lag_1', 'lag_2', 'lag_3'])
print(result.to_dataframe())
```

### Using Manual Groups

```python
from xeries import ManualPartitioner, ConditionalPermutationImportance

# Domain groups: with skforecast 0.21+ wide data, series are ordinal-encoded in X.
# Map integers 0,1,... in the same order as forecaster.series_names_in_ (see adapter.forecaster).
mapping = {
    0: 'urban',
    1: 'suburban',
    2: 'urban',
}

partitioner = ManualPartitioner(mapping, series_col=adapter.get_series_column())

explainer = ConditionalPermutationImportance(
    model=adapter,
    metric='mse',
    strategy='manual',
    partitioner=partitioner,
)

result = explainer.explain(X, y)
```

### Visualization

```python
from xeries.visualization import plot_importance_bar, plot_importance_heatmap

# Bar chart
fig, ax = plot_importance_bar(result, max_features=10)

# Heatmap comparing multiple cs-PFI configurations
results = {'Auto': result_auto, 'Manual': result_manual}
fig, ax = plot_importance_heatmap(results)
```

### Conditional SHAP and hierarchical rollup

```python
from xeries import ConditionalSHAP, HierarchicalExplainer, HierarchyDefinition, plot_hierarchy_bar

# Fit `model` on the feature columns. `series_col` is left out of the SHAP matrix.
shap_explainer = ConditionalSHAP(model, X_train, series_col='level')
shap_result = shap_explainer.explain(X_test)

hierarchy = HierarchyDefinition(
    levels=['state', 'store'],
    columns=['state_id', 'store_id'],
)
rolled = HierarchicalExplainer(shap_explainer, hierarchy).explain(X_test)
fig, ax = plot_hierarchy_bar(rolled, level='global')
```

## Not in this release

Feature dropping and causal importance are not in this release.

## Documentation

The library manual is at [https://docs.xeries.tech](https://docs.xeries.tech). The project site is [https://xeries.tech](https://xeries.tech).

## Spec-Driven Development

`xeries` is developed under the **[xeries-labs](https://github.com/xeries-labs)** Spec-Driven Development (SDD) program, governed by [`xeries-labs/xeries-governance`](https://github.com/xeries-labs/xeries-governance) (mounted in this repo as a git submodule at `.specify/`). Before contributing or asking an AI agent to work on this codebase, please read:

- [`AGENTS.md`](./AGENTS.md) — command-first agent contract (setup, lint, test, always / ask / never).
- `.specify/memory/constitution.md` — binding program rules (after `git submodule update --init`).
- `.specify/memory/roadmap.md` — the program-wide roadmap (xeries + xeries-bench).
- [`docs/contributing-sdd.md`](./docs/contributing-sdd.md) — full SDD workflow walkthrough (also rendered in the docs site).
- [`docs/pr-walkthrough.md`](./docs/pr-walkthrough.md) — 3-minute human PR review checklist (advisory pilot).

Backfilled specifications for the existing public surface live under [`specs/001-…`](./specs/) through [`specs/007-…`](./specs/). New features (e.g. `008-shapiq-explainer`) start with a `spec.md` from `.specify/templates/spec-template.md` and follow the constitution's gates.

## Development

Clone the repository (with the governance submodule):

```bash
git clone --recurse-submodules https://github.com/xeries-labs/xeries.git
cd xeries
```

If you cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

Install with development dependencies:

```bash
uv sync --dev
```

Run tests:

```bash
uv run pytest
```

Run linting:

```bash
uv run ruff check src tests
uv run ruff format src tests
```

Type checking:

```bash
uv run ty check src
```

Build documentation:

```bash
uv sync --group docs
uv run mkdocs serve
```

CI also runs `uv run ruff format --check src tests` and the marked pytest selection in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Repository layout

```
xeries/
├── .specify/           # governance submodule (do not edit here)
├── .github/            # CI and Copilot shims
├── .cursor/            # Cursor Spec Kit skills
├── specs/NNN-<slug>/   # SDD artefacts (Home repo: xeries)
├── src/xeries/         # library
├── tests/              # unit, integration, notebook tests
├── docs/               # MkDocs site
├── examples/           # runnable notebooks / scripts
└── pyproject.toml
```

## Public surface map

Consult the matching spec before changing these contracts. Names exported from `src/xeries/__init__.py` are public; anything else is internal.

| Module | What it owns | Backfilled spec |
| --- | --- | --- |
| `xeries.core` | `BaseExplainer`, `BasePartitioner`, `ModelProtocol`, `FeatureImportanceResult`, type aliases | `specs/001-core-contracts` |
| `xeries.partitioners` | `ManualPartitioner`, `TreePartitioner` | `specs/002-partitioners` |
| `xeries.importance.permutation` | `ConditionalPermutationImportance` | `specs/003-conditional-permutation-importance` |
| `xeries.adapters` | `BaseAdapter`, `SklearnAdapter`, `SkforecastAdapter`, `from_skforecast` | `specs/004-framework-adapters` |
| `xeries.importance.shap` | `ConditionalSHAP` | `specs/005-conditional-shap` |
| `xeries.hierarchy` | `HierarchyDefinition`, `HierarchicalAggregator`, `HierarchicalExplainer`, `HierarchicalResult` | `specs/006-hierarchical-explainer` |
| `xeries.visualization` | `plot_importance_*`, `plot_shap_*`, `plot_hierarchy_*` | `specs/007-visualization` |

## Contributing

Contributions are welcome under the project's Spec-Driven Development workflow. **Read [`AGENTS.md`](./AGENTS.md) and [`docs/contributing-sdd.md`](./docs/contributing-sdd.md) before starting.** `AGENTS.md` carries the commands and boundaries. The SDD page carries the spec → plan → tasks flow and repo-scope rules (for example why `lightgbm` belongs in `xeries-bench`). Reviewers use [`docs/pr-walkthrough.md`](./docs/pr-walkthrough.md).

Short version:

1. Fork the repository.
2. Open or update a spec under `specs/NNN-<slug>/` (use `.specify/templates/spec-template.md`). For mechanical refactors that preserve the public surface, cite the affected Backfilled spec(s) in the commit message instead of authoring a new one.
3. For new specs, fill out a `plan.md` and pass the **Constitution Check** gate before writing code.
4. Create a feature branch (`git checkout -b feature/<short-name>`).
5. Add tests **before** the implementation commit when you introduce a new public symbol (Principle III — Test-first for new contracts).
6. Run `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, `uv run mkdocs build --strict` locally before pushing.
7. Open a Pull Request — CI replays the same gates.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this library in your research, please cite:

```bibtex
@software{xeries,
  title = {xeries: Time Series eXplainability for Forecasting},
  author = {Kuti-Kreszács, Mátyás},
  year = {2026},
  doi = {10.5281/zenodo.19482748},
  publisher = {Zenodo},
  url = {https://github.com/xeries-labs/xeries},
}
```

### Related Publications

Research articles associated with `xeries` (see [`CITATION.cff`](./CITATION.cff) for full structured metadata):

- **Hierarchical Demand Forecasting XAI (RuleML+RR-Companion 2024)** — Kuti-Kreszács, M., *Optimising Hierarchical Demand Forecasting with Explainable AI: Insights into Key Drivers*, CEUR-WS Vol. 3816 ([ceur-ws.org/Vol-3816](https://ceur-ws.org/Vol-3816/)).
- **Global Feature Importance for Multi-Series Tree-Based Models (2026)** — Kuti-Kreszács, M., Dioșan, L. S., & Bodó, Z., *Towards Explainable Decision Support in Demand Forecasting: Global Feature Importance for Multi-Series Tree-Based Models*, *Acta Universitatis Sapientiae, Informatica*, 18(1), 13 ([DOI: 10.1007/s44427-026-00022-x](https://doi.org/10.1007/s44427-026-00022-x)); companion dataset on Figshare ([DOI: 10.6084/m9.figshare.28630484](https://doi.org/10.6084/m9.figshare.28630484)).
- **Beyond Global Averages (2026)** — Kuti-Kreszács, M., *Beyond Global Averages: Per-Series Conditional Permutation Importance for Explaining Heterogeneous Effects in Global Forecasting Models* ([mkk-phd-work/beyond-global-averages](https://github.com/mkk-phd-work/beyond-global-averages)).
- **Transient Feature Interactions via SHAP-IQ (ICCCI 2026)** — Kuti-Kreszács, M., & Dioșan, L., *Uncovering Transient Feature Interactions in Multi-Series Forecasting via Shapley Interaction Quantification*, Springer LNCS Vol. 16909 ([DOI: 10.1007/978-3-032-36871-3_26](https://doi.org/10.1007/978-3-032-36871-3_26)).

This project is informed by the following techniques and references:

- **Conditional Subgroup Permutation Feature Importance** (cs-PFI)
- **SHAP** (SHapley Additive exPlanations) — [Lundberg & Lee, 2017](https://arxiv.org/abs/1705.07874)
- **SHAP Interaction Values** — [Janzing et al., 2020](https://arxiv.org/abs/1908.08474)
- **Controlled Feature Dropping** — Model modification for importance estimation
- **Causal Inference** using **DoWhy** and **EconML** frameworks
- **skforecast** — [Multi-series forecasting framework](https://skforecast.org/)
