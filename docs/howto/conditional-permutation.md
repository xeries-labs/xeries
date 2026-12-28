# Conditional permutation importance

`ConditionalPermutationImportance` shuffles each feature inside subgroups and records the rise in forecast error. `strategy='auto'` learns the subgroups with `TreePartitioner`. `strategy='manual'` uses a `ManualPartitioner` or a `groups` array. The call returns a `FeatureImportanceResult`.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from xeries import ConditionalPermutationImportance

dates = pd.date_range('2024-01-01', periods=2, freq='D')
X = pd.DataFrame(
    {
        'lag_1': [1.0, 1.1, 3.0, 3.2],
        'lag_2': [0.9, 1.0, 2.8, 3.1],
    },
    index=pd.MultiIndex.from_product([['a', 'b'], dates], names=['level', 'date']),
)
y = pd.Series([1.0, 1.2, 3.1, 2.9], index=X.index)

model = RandomForestRegressor(n_estimators=20, random_state=0)
model.fit(X, y)

explainer = ConditionalPermutationImportance(
    model=model,
    metric='mse',
    strategy='auto',
    n_repeats=3,
    n_jobs=1,
    random_state=0,
)
result = explainer.explain(X, y, features=['lag_1', 'lag_2'])
print(result.to_dataframe())
```

`explain_per_series(X, y, series_col='level')` repeats that computation inside each series.

Notebooks: [basic usage](../examples/quickstart/01_basic_usage.ipynb) and [per-series importance](../examples/conditional_permutation/01_per_series_importance.ipynb).

API: [Importance](../api/importance.md).
