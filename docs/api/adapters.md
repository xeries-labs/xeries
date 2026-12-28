# Adapters

Adapters provide integration with forecasting frameworks.

## SklearnAdapter

Wraps a fitted scikit-learn estimator together with the training matrix passed at construction.

::: xeries.adapters.sklearn.SklearnAdapter
    options:
      show_root_heading: true
      show_source: true

## SkforecastAdapter

Integration with skforecast's ``ForecasterRecursiveMultiSeries`` (0.21+).

::: xeries.adapters.skforecast.SkforecastAdapter
    options:
      show_root_heading: true
      show_source: true

### Helper Function

::: xeries.adapters.skforecast.from_skforecast

## Base Adapter

::: xeries.adapters.base.BaseAdapter
    options:
      show_root_heading: true
      show_source: true
