# Conditional SHAP

`ConditionalSHAP` attributes each prediction to features. `explainer_type='auto'` selects `TreeExplainer` for tree ensembles, `LinearExplainer` for linear models, `DeepExplainer` for neural nets, and `KernelExplainer` otherwise. `background_strategy='series'` draws a background per series. `background_strategy='global'` draws one background from the whole table. Tree explainers ignore the background and score the batch directly.

Fit the estimator on the feature columns. `series_col` stays on the frame so each row can be tied to a series, and it is left out of the SHAP matrix.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from xeries import ConditionalSHAP

X = pd.DataFrame(
    {
        'series': [0, 0, 0, 0, 1, 1, 1, 1],
        'lag_1': [1.0, 1.2, 1.1, 0.9, 3.0, 2.8, 3.2, 2.7],
        'lag_2': [0.9, 1.1, 1.0, 0.8, 2.7, 3.0, 2.9, 2.6],
    }
)
y = pd.Series([1.1, 1.3, 1.2, 1.0, 2.9, 3.1, 3.0, 2.8])
features = ['lag_1', 'lag_2']

model = RandomForestRegressor(n_estimators=20, random_state=0)
model.fit(X[features], y)

explainer = ConditionalSHAP(model, X, series_col='series', random_state=0)
result = explainer.explain(X)
print(result.mean_abs_shap())
```

`explain_per_series(X)` returns a `dict` of series id to `SHAPResult`.

Pass the fitted tree estimator itself when you want `TreeExplainer`. An adapter is the right `model` for permutation importance. `shap.TreeExplainer` needs the underlying ensemble.

Notebook: [per-series SHAP](../examples/hierarchical/02_per_series_shap.ipynb).

API: [Conditional SHAP](../api/conditional-shap.md).

SHAP-IQ, feature dropping, and causal importance are not in this release.
