# Roll explanations up a hierarchy

`HierarchicalExplainer` runs a base explainer, then aggregates importance from the leaves toward the root. `HierarchyDefinition` accepts one of three strategies: level columns, a named-group regex on the series id, or an explicit series-id mapping. The result is a `HierarchicalResult`.

Fit the estimator on the numeric feature columns. Keep `series_col` and the hierarchy columns on the frame you explain. `ConditionalSHAP` leaves `series_col` and non-numeric columns out of the SHAP matrix. `HierarchicalExplainer` still reads those columns when it rolls the scores up.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from xeries import ConditionalSHAP, HierarchicalExplainer, HierarchyDefinition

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

hierarchy = HierarchyDefinition(
    levels=['state', 'store'],
    columns=['state_id', 'store_id'],
)
base = ConditionalSHAP(model, frame, series_col='series', random_state=0)
result = HierarchicalExplainer(base, hierarchy).explain(frame)

print(result.get_global())
print(result.get_level_df('state'))
```

The same wrapper accepts `ConditionalPermutationImportance`. Pass `y` in that case.

Notebooks: [hierarchical demand forecasting](../examples/hierarchical/01_hierarchical_demand_forecasting.ipynb) and [per-series SHAP](../examples/hierarchical/02_per_series_shap.ipynb).

API: [Hierarchy](../api/hierarchy.md).
