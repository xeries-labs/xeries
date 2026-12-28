# Adapt scikit-learn and skforecast

An adapter exposes `predict`, the training matrix, feature names, and the series column so an explainer can call the forecaster without knowing the framework. Two adapters ship: `SklearnAdapter` and `SkforecastAdapter` (`from_skforecast`).

## scikit-learn

`SklearnAdapter` stores the fitted estimator and the training matrix you pass in.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from xeries import ConditionalPermutationImportance, SklearnAdapter

X = pd.DataFrame(
    {
        'series': [0, 0, 0, 1, 1, 1],
        'lag_1': [1.0, 1.1, 1.2, 3.0, 3.2, 2.8],
        'lag_2': [0.9, 1.0, 1.1, 2.7, 3.0, 2.9],
    }
)
y = pd.Series([1.0, 1.2, 1.1, 3.1, 3.0, 2.9])

model = RandomForestRegressor(n_estimators=20, random_state=0)
model.fit(X, y)

adapter = SklearnAdapter(model, X, y, series_col='series')
X_train, y_train = adapter.get_training_data()

explainer = ConditionalPermutationImportance(
    model=adapter,
    metric='mse',
    strategy='auto',
    n_repeats=2,
    n_jobs=1,
    random_state=0,
)
result = explainer.explain(X_train, y_train, features=['lag_1', 'lag_2'])
print(result.to_dataframe())
```

Notebook: [basic usage](../examples/quickstart/01_basic_usage.ipynb) trains a scikit-learn model on lag features. The adapter above is the same `ModelProtocol` wrapped for `predict` and `get_training_data`.

## skforecast

Install `xeries[skforecast]`. Pass the same `series` object you gave to `fit`. skforecast 0.21+ writes the series id as `_level_skforecast` (ordinal codes in the same order as `forecaster.series_names_in_`).

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from skforecast.recursive import ForecasterRecursiveMultiSeries

from xeries import ConditionalPermutationImportance
from xeries.adapters import from_skforecast

dates = pd.date_range('2024-01-01', periods=48, freq='D')
series = pd.DataFrame(
    {
        'store_001': np.sin(np.arange(48) / 6) + 1,
        'store_002': np.cos(np.arange(48) / 6) + 2,
    },
    index=dates,
)

forecaster = ForecasterRecursiveMultiSeries(
    estimator=RandomForestRegressor(n_estimators=20, random_state=0),
    lags=7,
)
forecaster.fit(series=series)

adapter = from_skforecast(forecaster, series=series)
X, y = adapter.get_training_data()

explainer = ConditionalPermutationImportance(
    model=adapter,
    metric='mse',
    strategy='auto',
    n_repeats=2,
    n_jobs=1,
    random_state=0,
)
result = explainer.explain(X, y, features=adapter.get_lag_features())
print(result.to_dataframe())
```

Notebook: [skforecast integration](../examples/integrations/01_skforecast.ipynb).

API: [Adapters](../api/adapters.md).
