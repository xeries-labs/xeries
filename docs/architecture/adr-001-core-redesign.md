# ADR-001: Core 5-Layer Architecture Redesign (`v0.3.0`)

- **Status**: Proposed (for review prior to implementation — tracked in [`specs/020-core-architecture-redesign`](https://github.com/xeries-labs/xeries/tree/feat/020-core-architecture-redesign/specs/020-core-architecture-redesign))
- **Date**: 2027-01-02
- **Applies to**: `xeries` `v0.3.0` (consolidates unmerged `feat/008-shapiq-explainer`, `feat/015-grouped-conditional-pfi`, and `feat/016-scaler-aware-attributions`)
- **Downstream consumers**: `xeries-bench` (`009`, `017`, `018`, `019`), `xeries-dashboard` (`013`)

---

## 1. Context & Concrete Diagnosis

Between `v0.2.1` and the three feature branches authored for papers P4, P5, and P6 (`feat/008`, `feat/015`, `feat/016`), `xeries` proved its core mathematical capabilities — conditional subgroup PFI, grouped PFI, TreeSHAP/KernelSHAP, exact TreeSHAP-IQ, affine inverse scaling, and hierarchical rollups. However, layering three new specs onto the pre-SDD `v0.2.1` skeleton exposed **six structural faults** that will compound badly if shipped into `v0.3.0` and pinned by `xeries-bench` and `xeries-dashboard`:

| # | Concrete Symptom in `v0.2.1` + `008`/`015`/`016` | Root Architectural Cause |
| --- | --- | --- |
| 1 | **Duplicated DataFrame parsing in 6 modules**: `_get_series_ids` / `_level_skforecast` vs `level` vs `MultiIndex` vs `DatetimeIndex` logic is copy-pasted across `permutation.py`, `shap.py`, `shapiq.py`, `tree.py`, `manual.py`, and `hierarchy/definition.py`. | **Primitive Obsession** — raw `pd.DataFrame` flows everywhere with implicit conventions instead of a parsed domain value object. |
| 2 | **Growing fat adapter interface**: `BaseAdapter` accumulated `get_training_data`, `predict`, `get_feature_names`, `get_series_column`, `get_underlying_model`, and `get_series_transformers` — forcing every adapter to know about tree unwrapping and scalers, while callers still have to assemble `(X, y, series_col, transformers)` manually. | **Violated Interface Segregation** — unrelated capabilities (prediction, tree access, data extraction, scaling) are bolted onto one ABC. |
| 3 | **Inconsistent explainer constructors & misleading names**: `ConditionalPermutationImportance(model, metric, strategy, ...)` vs `ConditionalSHAP(model, background_data, series_col, ...)` vs `ConditionalSHAPIQ(model, background_data=None, *, series_col, ...)`; every class is prefixed `Conditional*` even when run with `background_strategy="global"` or unconditional groups; dead `CausalExplainer`/`CausalResult`/`RefutationResult` stubs sit unused in `core/`. | **Missing unified lifecycle & implicit conditioning** — conditioning mode is encoded in class names instead of an explicit parameter. |
| 4 | **Monolithic `core/types.py` (1,073 lines on `feat/016`) & uneven serialization**: `core/types.py` mixes type aliases, affine math, 5 result classes, and serialization; only `InteractionValuesResult` has `.save()`/`.load()`/`.to_dict()`, leaving `FeatureImportanceResult`, `SHAPResult`, and `HierarchicalResult` unserializable for `xeries-dashboard`. | **Violated Single Responsibility** — result containers lack a uniform serializable envelope and method-agnostic naming. |
| 5 | **Broken string-matching dispatch & tree-only hierarchy**: `HierarchicalExplainer._detect_explainer_type()` (`src/xeries/hierarchy/explainer.py:74–83`) checks `if "SHAP" in class_name` — which **misclassifies `ConditionalSHAPIQ`** as `"shap"` and crashes with `TypeError: Expected SHAPResult, got InteractionValuesResult`! Moreover, `HierarchyDefinition` assumes a strict nested tree, whereas real forecasting benchmarks (M5 P5: `state * category`; M5 full: `(state / store) * (cat / dept)`) are **grouped/crossed or mixed** structures (FPP3 Ch. 11). | **String-based type dispatch & inheritance over composition** — local attributions should compose with post-hoc `aggregate(result, structure)` instead of re-wrapping explainers. |
| 6 | **Bloated root `__init__.py` (39 symbols, eager `matplotlib` import)**: `import xeries` eagerly imports `matplotlib.pyplot` via `xeries.visualization`, penalizing headless CLI/benchmark startup (`xeries-bench`) and blurring the core API with 16 plotting helpers. | **Missing namespace boundary** — presentation (`viz`) is eagerly coupled to core package import. |

Because `xeries` is still pre-`1.0` (`v0.2.1`) and `008`/`015`/`016` have not been merged or released yet, **`v0.3.0` is the ideal clean break** to establish a rock-solid, textbook 5-layer architecture before `xeries-bench` and `xeries-dashboard` pin `v0.3.0`.

---

## 2. Target 5-Layer Architecture Overview

```mermaid
flowchart TB
    subgraph L1 ["Layer 1: Core Domain & Contracts (xeries.core)"]
        direction LR
        DATA["data.py<br/>PanelData"]
        PROTO["protocols.py<br/>TabularModel, TreeModelProvider,<br/>PanelDataExtractor, BaseExplainer"]
        SCALE["scaling.py<br/>extract_affine_params,<br/>resolve_row_affine_params"]
        RES["results.py<br/>BaseResult, ImportanceResult,<br/>AttributionResult, InteractionResult,<br/>AggregatedResult"]
    end

    subgraph L2 ["Layer 2: Framework Adapters & Partitioners"]
        direction LR
        ADP["adapters/<br/>SklearnAdapter, SkforecastAdapter,<br/>from_skforecast -> to_panel_data()"]
        PART["partitioners/<br/>TreePartitioner, ManualPartitioner"]
    end

    subgraph L3 ["Layer 3: Explainers (xeries.explainers)"]
        direction LR
        PFI["pfi.py<br/>PFIExplainer"]
        SHAP["shap.py<br/>SHAPExplainer"]
        SHAPIQ["shapiq.py<br/>SHAPIQExplainer"]
    end

    subgraph L4 ["Layer 4: Series Structure & Post-Hoc Composition (xeries.structure)"]
        direction LR
        STRUCT["definition.py<br/>SeriesStructure (/, *, mixed)"]
        AGG["aggregator.py<br/>aggregate(result, structure)"]
        SEXPL["explainer.py<br/>StructuredExplainer (non-local PFI)"]
    end

    subgraph L5 ["Layer 5: Lazy Visualization (xeries.viz — NOT imported by import xeries)"]
        direction LR
        VIZ["importance.py, shap.py,<br/>interactions.py, structure.py"]
    end

    ADP --> DATA
    ADP -.implements.-> PROTO
    PART -.implements.-> PROTO
    DATA --> PFI
    DATA --> SHAP
    DATA --> SHAPIQ
    PART --> PFI
    PFI --> RES
    SHAP --> RES
    SHAPIQ --> RES
    SCALE --> RES
    RES --> AGG
    STRUCT --> AGG
    STRUCT --> SEXPL
    PFI --> SEXPL
    SEXPL --> RES
    RES --> VIZ
```

Dependencies flow **strictly downward** (`viz` → `structure` → `explainers` → `adapters`/`partitioners` → `core`). Zero circular imports; `xeries.core` depends only on `numpy`, `pandas`, and stdlib (`json`, `pathlib`, `dataclasses`, `typing`).

---

## 3. Architectural Decisions (6 Locked Decisions)

### Decision 1 — `PanelData`: *Parse, Don't Validate*

**Software Engineering Principle**: *Parse, Don't Validate* (Alexis King) — transform unstructured inputs (`pd.DataFrame` with implicit index/column conventions) into a well-typed, invariant-enforcing value object **once at the system boundary**, so internal components never re-validate or guess schema conventions.

**Design (`src/xeries/core/data.py`)**:

```python
@dataclass(frozen=True)
class PanelData:
    X: pd.DataFrame
    y: NDArray[np.floating[Any]] | None = None
    series_ids: pd.Series | None = None
    timestamps: pd.Index | None = None
    scalers: Mapping[Any, Any] | Any | None = None
    metadata: pd.DataFrame | None = None  # hierarchy, grouping, and regime columns
```

- **Boundary normalization**: Every explainer accepts `PanelData | pd.DataFrame` and normalizes via `PanelData.from_dataframe(X, y=..., series_col=..., time_col=..., metadata_cols=..., scalers=...)` in one place.
- **Invariants checked once at construction**: `len(y) == len(X)`, `len(series_ids) == len(X)`, `len(timestamps) == len(X)`, `len(metadata) == len(X)` (when present); defensive copies/reset indices guarantee row alignment.
- **Rich metadata (FPP3 Ch. 11)**: `metadata` carries arbitrary non-model columns (`state_id`, `store_id`, `cat_id`, `dept_id`, `promo_regime`, `is_holiday_window`) aligned 1:1 with `X`, decoupling structural/regime annotations from the estimator's numeric feature matrix.
- **Synchronized slicing**: `panel.slice(mask)` returns a new `PanelData` filtering `X`, `y`, `series_ids`, `timestamps`, and `metadata` together.

**Consequences**: Eliminates 6 duplicated `_get_series_ids`/`_get_timestamps` implementations; guarantees `X`, `series_ids`, `timestamps`, and `metadata` can never drift out of alignment.

---

### Decision 2 — Small Capability `Protocol`s: *Interface Segregation & Dependency Inversion*

**Software Engineering Principles**:
- *Interface Segregation Principle (ISP)* — clients should not be forced to depend on methods they do not use.
- *Dependency Inversion Principle (DIP)* — high-level explainers depend on small abstract capabilities (`Protocol`s), never on concrete framework adapters (`skforecast`, `sklearn`, future `darts` or TSFMs).

**Design (`src/xeries/core/protocols.py`)**:

```python
@runtime_checkable
class TabularModel(Protocol):
    def predict(self, X: pd.DataFrame) -> NDArray[np.floating[Any]]: ...

@runtime_checkable
class TreeModelProvider(Protocol):
    def get_tree_model(self) -> Any: ...

@runtime_checkable
class PanelDataExtractor(Protocol):
    def to_panel_data(self, *args: Any, **kwargs: Any) -> PanelData: ...
```

- **Single adapter entry point**: `adapter.to_panel_data(...) -> PanelData` replaces the multi-call ceremony (`get_training_data()` + `get_series_column()` + `get_series_transformers()` + `encoding_mapping_` decoding). For `SkforecastAdapter`, `to_panel_data(series=..., exog=..., metadata=...)` produces a ready-to-explain `PanelData` with decoded `series_ids`, `DatetimeIndex` `timestamps`, and fitted per-series `scalers` already attached!
- **Tree unwrapping via capability**: `SHAPExplainer` and `SHAPIQExplainer` check `isinstance(model, TreeModelProvider)` → `model.get_tree_model()`, cleanly unwrapping `SklearnAdapter` and `SkforecastAdapter` without any `if isinstance(model, SkforecastAdapter)` coupling.
- **Future extension slot**: A future `SequenceForecastModel` protocol (for pretrained TSFMs graduating from `xeries-foundation`) plugs into the same `protocols.py` layer without touching `TabularModel` or existing explainers.

**Consequences**: Adding a new framework adapter (e.g. `specs/012-darts-adapter`) requires implementing only `TabularModel` + `PanelDataExtractor` (and `TreeModelProvider` only if wrapping a tree model).

---

### Decision 3 — Unified Explainer Contract & Explicit `conditioning`: *Liskov Substitution & Explicit Over Implicit*

**Software Engineering Principles**:
- *Liskov Substitution Principle (LSP)* — all explainers share a predictable lifecycle and signature shape.
- *Explicit is better than implicit* — conditioning strategy is an explicit, typed, inspectable parameter recorded on every result rather than hidden in a class name.

**Design (`src/xeries/explainers/`)**:

- **Familiar two-step lifecycle** (matching `shap` / `shapiq`):
  1. `explainer = <Method>Explainer(model, ..., background: PanelData | pd.DataFrame | None = None)`
  2. `result = explainer.explain(data: PanelData | pd.DataFrame, ...)`
- **Honest class names + explicit `conditioning`**:
  - `PFIExplainer(model, *, metric="mse", conditioning="tree", partitioner=None, n_repeats=5, n_jobs=-1, random_state=None, greater_is_better=None)`
    - `conditioning: Literal["global", "series", "tree", "manual"] = "tree"`
    - `explain(data, y=None, *, features=None, feature_groups=None, groups=None) -> ImportanceResult`
    - `explain_per_series(data, y=None, *, features=None, feature_groups=None, min_samples=10) -> dict[Any, ImportanceResult]`
  - `SHAPExplainer(model, *, background=None, conditioning="series", explainer_type="auto", n_background_samples=100, output_scale="model", random_state=None, explainer=None)`
    - `conditioning: Literal["global", "series"] = "series"` (controls background sampling on non-tree paths; recorded in result envelope)
    - `explain(data, *, feature_names=None, mask=None) -> AttributionResult`
    - `explain_instance(instance, ...) -> AttributionResult`, `explain_per_series(data, ...) -> dict[Any, AttributionResult]`
  - `SHAPIQExplainer(model, *, background=None, conditioning="series", max_order=2, min_order=0, index="k-SII", explainer_type="auto", n_background_samples=100, imputer="marginal", budget=None, n_jobs=None, output_scale="model", random_state=None, explainer=None)`
    - `conditioning: Literal["global", "series"] = "series"`
    - `explain(data, *, mask=None, feature_names=None, budget=None, n_jobs=None) -> InteractionResult`
    - `explain_instance(...)`, `explain_per_series(...)`, `global_interactions(...)`
- **Remove dead stubs (*YAGNI*)**: Remove unused `CausalExplainer`, `CausalResult`, and `RefutationResult` from `core/`. When `specs/011-causal-feature-importance` is authored (after resolving the `econml` vs `shap>=0.49.1` dependency conflict), it will implement `BaseExplainer` + a proper serializable `BaseResult` subclass cleanly.

---

### Decision 4 — Method-Agnostic Immutable Results & Modular `core/`: *Single Responsibility & Uniform Serialization*

**Software Engineering Principle**: *Single Responsibility Principle (SRP)* & *Data-Oriented Design* — separate data containers, protocols, affine scaling math, and serialization so every result type obeys one uniform contract across `xeries`, `xeries-bench`, and `xeries-dashboard`.

**Module split (`src/xeries/core/`)**:
- `core/data.py` — `PanelData`
- `core/protocols.py` — `TabularModel`, `TreeModelProvider`, `PanelDataExtractor`, `BasePartitioner`, `BaseExplainer`, `LocalResultProtocol`
- `core/scaling.py` — `extract_affine_params`, `resolve_row_affine_params` (4-point `{-1, 0, 1, 2}` linearity check rejecting non-affine transformers)
- `core/results.py` — `BaseResult` + 4 frozen, method-agnostic result dataclasses:
  - **`ImportanceResult`** (global or per-series scalar importances: PFI, grouped PFI, future feature dropping)
  - **`AttributionResult`** (per-sample order-1 local attributions: SHAP, future Integrated Gradients / LIME)
  - **`InteractionResult`** (per-sample order-2..`max_order` local interactions: SHAP-IQ)
  - **`AggregatedResult`** (multi-level structured rollups across nested, grouped, or mixed `SeriesStructure`s)

**Shared `BaseResult` Envelope** (present on all 4 result classes):

| Field | Type | Purpose |
| --- | --- | --- |
| `method` | `str` | Concrete method identifier (e.g. `"pfi"`, `"grouped_pfi"`, `"shap_tree"`, `"shapiq_tree"`) |
| `conditioning` | `str` | Conditioning strategy used (`"global"`, `"series"`, `"tree"`, `"manual"`) |
| `feature_names` | `tuple[str, ...]` | Ordered feature or feature-group names |
| `scale_space` | `Literal["model", "original"]` | Target unit space (`"model"` or inverse-transformed `"original"`) |
| `schema_version` | `str` | Serialization schema version (`"1.0.0"`) |
| `provenance` | `dict[str, Any]` | Reproducibility metadata (`xeries_version`, seed, explainer kwargs, index, budget) |

**Uniform Serialization Contract** (on ALL 4 result types):
- `.to_dataframe(...) -> pd.DataFrame`
- `.to_dict() -> dict[str, Any]` / `.from_dict(payload) -> Self`
- `.save(path: str | Path) -> Path` / `.load(path: str | Path) -> Self` — compressed `.npz` archive with UTF-8 JSON header (`__metadata__`) + `float64` NumPy arrays, loaded strictly with `allow_pickle=False` and **zero `shap`/`shapiq` runtime imports**.

**Consequences**: `xeries-dashboard` (`specs/013`) can deserialize *any* result (`ImportanceResult`, `AttributionResult`, `InteractionResult`, `AggregatedResult`) using one identical `.load()` pattern with zero `shap`, `shapiq`, or `lightgbm` runtime dependencies.

---

### Decision 5 — FPP3 `SeriesStructure` & Composable Post-Hoc Operations: *Composition Over Inheritance & Open/Closed*

**Software Engineering Principles**:
- *Composition over Inheritance* & *Open/Closed Principle (OCP)* — adding a new local explainer (e.g. `SHAPIQExplainer` or a future gradient explainer) should automatically work with slicing, inverse-scaling, and multi-level aggregation without editing a central switch statement.

**Design (`src/xeries/structure/`)**:

1. **`SeriesStructure`** (`structure/definition.py`) — models all three FPP3 Chapter 11 time-series structures over `PanelData.metadata` (or explicit mapping/regex):
   - **Nested hierarchy (`/`)**: `SeriesStructure.from_formula("state / store / item")` → levels `["global", "state", "store", "item"]`.
   - **Grouped / crossed (`*`)**: `SeriesStructure.from_formula("state * category")` → levels `["global", "state", "category", "state*category"]` (directly models M5 P5's 9 `{CA, TX, WI} × {FOODS, HOBBIES, HOUSEHOLD}` cohorts!).
   - **Mixed**: `SeriesStructure.from_formula("(state / store) * (cat / dept)")` → full M5 retail structure!
2. **Composable post-hoc operations** (pure, non-mutating — never re-run the explainer!):
   - `result.slice(mask) -> Self` — filters `AttributionResult` or `InteractionResult` to a regime / event window (e.g., `promo_a == 1` vs `0`).
   - `result.inverse_transform(scalers) -> Self` — exact affine back-transformation (slope-only $s_s$ on attributions/interactions; $s_s \phi_0 + b_s$ on `base_values`), preserving exact additivity and `k-SII` efficiency.
   - `aggregate(result, structure, *, levels=None, agg="mean_abs", include_raw=True) -> AggregatedResult` — works uniformly on **both** `AttributionResult` and `InteractionResult` (aggregating local values across every cohort defined by `structure`), via `LocalResultProtocol` — **zero class-name string matching**!
3. **`StructuredExplainer(explainer, structure)`** (`structure/explainer.py`):
   - Thin protocol-based orchestrator for **non-local** explainers (specifically `PFIExplainer`, where importance must be recomputed per cohort because metric drops are non-additive across subsets), while delegating local explainers cleanly to `aggregate(explainer.explain(panel), structure)`. Dispatches via `isinstance(result, LocalResultProtocol)` — never `if "SHAP" in class_name`!

---

### Decision 6 — Slim Root Namespace & Lazy `xeries.viz`: *Minimal Surface & Zero Eager Plotting Overhead*

**Software Engineering Principle**: *Separation of Concerns & Minimal Public Surface* — keep the top-level import fast, headless-friendly, and scannable; isolate presentation (`matplotlib`) in an explicit subpackage.

**Root `xeries/__init__.py` (~16 core symbols, ZERO `matplotlib` import)**:

```python
__all__ = [
    "__version__",
    # Data & Structure
    "PanelData",
    "SeriesStructure",
    "aggregate",
    # Explainers
    "PFIExplainer",
    "SHAPExplainer",
    "SHAPIQExplainer",
    "StructuredExplainer",
    # Partitioners
    "ManualPartitioner",
    "TreePartitioner",
    # Adapters
    "SklearnAdapter",
    "SkforecastAdapter",
    "from_skforecast",
    # Results
    "ImportanceResult",
    "AttributionResult",
    "InteractionResult",
    "AggregatedResult",
]
```

**Lazy `xeries.viz` package (`src/xeries/viz/`)**:
- Only imported when the user explicitly writes `from xeries.viz import ...` (or `import xeries.viz as xviz`).
- Verified by contract test: `import xeries` in a fresh Python subprocess leaves `"matplotlib" not in sys.modules`.
- Modules: `viz/importance.py`, `viz/shap.py`, `viz/interactions.py`, `viz/structure.py` (all pure `matplotlib`, accepting `ax=None`, returning `(Figure, Axes)`, never calling `plt.show()`, never mutating inputs, zero `shapiq`/`networkx` runtime dependency).

**Clean 6-package source layout**:

```text
src/xeries/
├── __init__.py
├── _version.py
├── core/
│   ├── __init__.py
│   ├── data.py           # PanelData
│   ├── protocols.py      # TabularModel, TreeModelProvider, PanelDataExtractor, Base*
│   ├── results.py        # BaseResult, ImportanceResult, AttributionResult, InteractionResult, AggregatedResult
│   └── scaling.py        # extract_affine_params, resolve_row_affine_params
├── adapters/
│   ├── __init__.py
│   ├── base.py           # BaseAdapter convenience ABC
│   ├── sklearn.py        # SklearnAdapter
│   └── skforecast.py     # SkforecastAdapter, from_skforecast
├── partitioners/
│   ├── __init__.py
│   ├── manual.py         # ManualPartitioner
│   └── tree.py           # TreePartitioner (single & multi-column groups)
├── explainers/
│   ├── __init__.py
│   ├── pfi.py            # PFIExplainer
│   ├── shap.py           # SHAPExplainer
│   └── shapiq.py         # SHAPIQExplainer (lazy shapiq import)
├── structure/
│   ├── __init__.py
│   ├── definition.py     # SeriesStructure (/, *, mixed)
│   ├── aggregator.py     # aggregate(result, structure)
│   └── explainer.py      # StructuredExplainer
└── viz/
    ├── __init__.py
    ├── importance.py     # plot_importance_*
    ├── shap.py           # plot_shap_*
    ├── interactions.py   # plot_interaction_*, plot_transient_interactions
    └── structure.py      # plot_structure_*
```

---

## 4. End-to-End Code Examples (P4, P5, P6)

### Example 1 — P4: Grouped Conditional PFI (`r2`) + Affine-Scaled SHAP

```python
from xeries import (
    PFIExplainer,
    SHAPExplainer,
    from_skforecast,
)
from xeries.viz import plot_importance_bar, plot_shap_bar

# Single boundary parse: extracts X, y, decoded series_ids, timestamps, AND fitted scalers
adapter = from_skforecast(forecaster, series=series_dict, exog=exog_dict)
panel = adapter.to_panel_data()

# 1. Grouped conditional PFI (jointly permutes correlated lag_* within tree leaves)
pfi = PFIExplainer(
    adapter,
    metric="r2",            # automatically greater_is_better=True -> positive R2 drops
    conditioning="tree",    # explicit cs-PFI conditioning
    n_repeats=20,
    random_state=0,         # SeedSequence-based, 0 is valid & deterministic
)
pfi_res = pfi.explain(
    panel,
    feature_groups={
        "lags": adapter.get_lag_features(),
        "holiday": ["holiday"],
        "weather": ["weather"],
        "series_id": ["_level_skforecast"],
    },
)
pfi_res.save("runs/p4/grouped_pfi.npz")

# 2. Scaler-aware TreeSHAP (unwraps TreeModelProvider, keeps _level_skforecast)
shap_res = SHAPExplainer(adapter, conditioning="series").explain(panel)
shap_orig = shap_res.inverse_transform(panel.scalers)  # exact additivity in original units
shap_orig.save("runs/p4/shap_original.npz")

fig, ax = plot_importance_bar(pfi_res)
fig2, ax2 = plot_shap_bar(shap_orig)
```

### Example 2 — P5: Per-Series Heterogeneity & M5 Crossed/Mixed `SeriesStructure`

```python
from xeries import (
    PFIExplainer,
    SHAPExplainer,
    SeriesStructure,
    StructuredExplainer,
    aggregate,
    from_skforecast,
)
from xeries.viz import plot_structure_heatmap

# Attach M5 state_id and cat_id into PanelData.metadata (not model features!)
adapter = from_skforecast(m5_forecaster, series=m5_series, exog=m5_exog)
panel = adapter.to_panel_data(metadata=m5_meta_df[["state_id", "cat_id"]])

# Crossed (grouped) FPP3 structure: state * category (9 cohorts + state & cat marginals + global)
m5_structure = SeriesStructure.from_formula("state_id * cat_id")

# Non-local PFI: StructuredExplainer recomputes metric drops per cohort via protocol
pfi = PFIExplainer(adapter, metric="mse", conditioning="series", n_repeats=20, random_state=42)
pfi_struct = StructuredExplainer(pfi, m5_structure).explain(panel)
pfi_struct.save("runs/p5/m5_pfi_structured.npz")

# Local SHAP: pure post-hoc composition (no re-running explainer!)
shap_local = SHAPExplainer(adapter, output_scale="original").explain(panel)
shap_struct = aggregate(shap_local, m5_structure, agg="mean_abs")

fig, ax = plot_structure_heatmap(shap_struct, level="state_id*cat_id")
```

### Example 3 — P6: Transient TreeSHAP-IQ + 1st-Order SHAP Baseline + Regime Slicing

```python
from xeries import (
    SHAPExplainer,
    SHAPIQExplainer,
    SeriesStructure,
    aggregate,
    from_skforecast,
)
from xeries.viz import plot_interaction_heatmap, plot_transient_interactions

# 7-feature P6 model: lag_1, lag_2, lag_7, _level_skforecast, promo_a, promo_b, weekend
adapter = from_skforecast(p6_forecaster, series=p6_series, exog=p6_exog)
panel = adapter.to_panel_data(metadata=p6_exog[["promo_a", "promo_b", "weekend"]])

promo_active = (panel.X["promo_a"] == 1) | (panel.X["promo_b"] == 1)

# 1. Exact TreeSHAP-IQ (batched explain_X, preserves _level_skforecast, decodes product_a/b/c)
shapiq_exp = SHAPIQExplainer(adapter, index="k-SII", max_order=2, n_jobs=-1, random_state=42)
inter_res = shapiq_exp.explain(panel, mask=promo_active)

# Composable post-hoc transforms (all pure, non-mutating)
inter_orig = inter_res.inverse_transform(panel.scalers)
weekend_promos = inter_orig.slice(lambda df: (df["promo_a"] == 1) & (df["weekend"] == 1))
local_df = inter_orig.local_interactions(
    pairs=[("_level_skforecast", "promo_a"), ("promo_a", "weekend")],
    series_id="product_a",
)
inter_orig.save("runs/p6/shapiq_interactions.npz")  # readable by xeries-dashboard without shapiq!

# 2. 1st-order TreeSHAP baseline on the exact same 7-feature adapter + panel
shap_baseline = SHAPExplainer(adapter, output_scale="original").explain(panel, mask=promo_active)
shap_baseline.save("runs/p6/shap_baseline.npz")

fig, ax = plot_interaction_heatmap(inter_orig, series_id="product_a")
fig2, ax2 = plot_transient_interactions(inter_orig, series_id="product_a", window=3)
```

---

## 5. Migration Map from `v0.2.1` and Unmerged `feat/008`, `feat/015`, `feat/016`

All validated algorithms, bug fixes, and contract tests from `feat/008`, `feat/015`, and `feat/016` fold directly into `specs/020-core-architecture-redesign` with **zero wasted work**:

| Previous Location / Branch | Destination in `v0.3.0` (`specs/020`) | Notes |
| --- | --- | --- |
| `v0.2.1` `core/base.py` (`BaseExplainer`, `BasePartitioner`, `MetricBasedExplainer`, `AttributionExplainer`) | `core/protocols.py` | `CausalExplainer` removed (*YAGNI*; deferred to `011`). |
| `v0.2.1` `core/types.py` (`FeatureImportanceResult`, `SHAPResult`) | `core/results.py` (`ImportanceResult`, `AttributionResult`) | Gain uniform `BaseResult` envelope + `.save()`/`.load()`/`.to_dict()`/`.from_dict()`. `CausalResult`/`RefutationResult` deferred to `011`. |
| `feat/008` `core/types.py` (`InteractionValuesResult` + zero-`shapiq` `.npz` I/O) | `core/results.py` (`InteractionResult`) | Reuses exact `.npz` + JSON `allow_pickle=False` serializer, generalized to all 4 result classes; `slice_regime` renamed to uniform `slice`. |
| `feat/008` `importance/shapiq.py` (`ConditionalSHAPIQ`) | `explainers/shapiq.py` (`SHAPIQExplainer`) | Reuses `TreeExplainer`/`TabularExplainer` auto-detect, batched `explain_X`, single-leaf tree guard, `_level_skforecast` preservation, `SeedSequence` RNG; consumes `PanelData` + `TreeModelProvider`. |
| `feat/008` `visualization/interaction_plots.py` | `viz/interactions.py` | Identical 4 pure-`matplotlib` functions, operating on `InteractionResult`. |
| `feat/015` `partitioners/{tree,manual}.py` + `importance/permutation.py` | `partitioners/{tree,manual}.py` + `explainers/pfi.py` (`PFIExplainer`) | Preserves multi-column `TreePartitioner` exclusion & standardization, joint within-subgroup row permutation (`feature_groups`), `r2` sign fix (`greater_is_better`), and `random_state=0` `SeedSequence` fix; adds explicit `conditioning="global"|"series"|"tree"|"manual"`. |
| `feat/016` `core/types.py` (`_extract_affine_params`, `inverse_transform`) | `core/scaling.py` + `AttributionResult.inverse_transform` + `InteractionResult.inverse_transform` | Preserves exact 4-point affine check and slope-only vs full-affine math verbatim. |
| `feat/016` `adapters/{base,sklearn,skforecast}.py` (`get_underlying_model`, `get_series_transformers`) | `adapters/{base,sklearn,skforecast}.py` (`get_tree_model`, `to_panel_data`) | Consolidated into `TreeModelProvider` + `PanelDataExtractor.to_panel_data()`. |
| `feat/016` `importance/shap.py` (adapter unwrapping + `_level_skforecast` preservation) | `explainers/shap.py` (`SHAPExplainer`) | Consumes `PanelData` + `TreeModelProvider`, returns `AttributionResult` with uniform serialization. |
| `v0.2.1` `hierarchy/{definition,aggregator,explainer,types}.py` | `structure/{definition,aggregator,explainer}.py` + `core/results.py` (`AggregatedResult`) | Upgraded from tree-only `HierarchyDefinition` to FPP3 `SeriesStructure` (`/`, `*`, mixed); replaces string-dispatching `HierarchicalExplainer` with post-hoc `aggregate()` + protocol-based `StructuredExplainer`. |
| `v0.2.1` `visualization/{plots,hierarchy_plots}.py` | `viz/{importance,shap,structure}.py` | Lazy-imported under `xeries.viz`; `plot_hierarchy_*` renamed `plot_structure_*` accepting `AggregatedResult`. |

### `v0.2.1` → `v0.3.0` Breaking-Change Policy

`xeries` is pre-`1.0` (`0.x` semver). Because downstream repos (`xeries-bench`, `xeries-dashboard`) pin explicit tags (`@v0.2.1` today, `@v0.3.0` after release), `v0.3.0` adopts the clean redesigned API directly without indefinite legacy alias shims, accompanied by a clear upgrade table in the release notes and documentation.

---

## 6. Risks & Mitigations

| Risk | Mitigation |
| --- | --- |
| Existing `v0.2.1` unit tests and notebooks (`examples/`) reference old symbol names (`ConditionalPermutationImportance`, `ConditionalSHAP`, `HierarchyDefinition`, `xeries.visualization`). | Update all unit tests, integration tests, example notebooks, and manual docs inside `specs/020` before merging; keep `mkdocs build --strict` and `pytest` 100% green as hard gates. |
| `xeries-bench` (`017`/`019`) currently pins `xeries @ v0.2.1`. | `xeries-bench` continues passing on `@v0.2.1` until `xeries` tags `v0.3.0`, at which point `xeries-bench` bumps its pin in a single atomic PR (`pyproject.toml` + `uv.lock` + `009`/`018` harnesses). |
| Formula parser edge cases in `SeriesStructure.from_formula` (parentheses, mixed `/` and `*`, invalid column names). | Keep the grammar small and formally specified (recursive descent over `ident`, `/`, `*`, `(...)`), validate all referenced columns against `PanelData.metadata` (or `X`), and back with exhaustive contract tests. |
