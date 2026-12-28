# Plot a result

Plot helpers turn a result object into a matplotlib `(Figure, Axes)` pair. They do not recompute attributions and they do not change the result. Display or save the figure yourself. Install matplotlib (`pip install matplotlib`) before calling them.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from xeries import (
    ConditionalPermutationImportance,
    ConditionalSHAP,
    HierarchicalExplainer,
    HierarchyDefinition,
    plot_hierarchy_bar,
    plot_importance_bar,
    plot_shap_bar,
)

frame = pd.DataFrame(
    {
        'series': [0, 0, 0, 0, 1, 1, 1, 1],
        'lag_1': [1.0, 1.2, 1.1, 0.9, 3.0, 2.8, 3.2, 2.7],
        'lag_2': [0.9, 1.1, 1.0, 0.8, 2.7, 3.0, 2.9, 2.6],
        'state_id': ['TX', 'TX', 'TX', 'TX', 'WI', 'WI', 'WI', 'WI'],
        'store_id': ['TX_1', 'TX_1', 'TX_1', 'TX_1', 'WI_1', 'WI_1', 'WI_1', 'WI_1'],
    }
)
features = ['lag_1', 'lag_2']
y = pd.Series([1.1, 1.3, 1.2, 1.0, 2.9, 3.1, 3.0, 2.8])
model = RandomForestRegressor(n_estimators=20, random_state=0)
model.fit(frame[features], y)

permutation = ConditionalPermutationImportance(
    model=model,
    metric='mse',
    strategy='auto',
    n_repeats=2,
    n_jobs=1,
    random_state=0,
).explain(frame[features], y, features=features)
fig, ax = plot_importance_bar(permutation, max_features=10)

shap_result = ConditionalSHAP(model, frame, series_col='series', random_state=0).explain(frame)
fig, ax = plot_shap_bar(shap_result, max_features=10)

hierarchy = HierarchyDefinition(levels=['state', 'store'], columns=['state_id', 'store_id'])
rolled = HierarchicalExplainer(
    ConditionalSHAP(model, frame, series_col='series', random_state=0),
    hierarchy,
).explain(frame)
fig, ax = plot_hierarchy_bar(rolled, level='global')
```

Other helpers, same containers:

- `plot_importance_heatmap`, `plot_importance_comparison`, and `plot_importance_per_series` take `FeatureImportanceResult` values.
- `plot_shap_summary` takes a `SHAPResult`.
- `plot_hierarchy_violin`, `plot_hierarchy_comparison`, `plot_hierarchy_heatmap`, `plot_hierarchy_summary`, and `plot_hierarchy_tree` take a `HierarchicalResult`.

Notebooks: [basic usage](../examples/quickstart/01_basic_usage.ipynb) and [hierarchical demand forecasting](../examples/hierarchical/01_hierarchical_demand_forecasting.ipynb).

API: [Visualization](../api/visualization.md).
