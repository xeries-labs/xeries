# API Reference

The public surface, split so each symbol is documented on one page.

## Importance

- [ConditionalPermutationImportance](importance.md) shuffles features inside subgroups and returns a `FeatureImportanceResult`.
- [Conditional SHAP](conditional-shap.md) documents `ConditionalSHAP` and `SHAPResult`.
- [SHAP-IQ](shapiq.md) documents `ConditionalSHAPIQ` and `InteractionValuesResult`.

## Partitioners

- [Partitioners](partitioners.md) documents `ManualPartitioner`, `TreePartitioner`, and `BasePartitioner`.

## Adapters

- [Adapters](adapters.md) documents `SklearnAdapter`, `SkforecastAdapter`, `from_skforecast`, and `BaseAdapter`.

## Hierarchy

- [Hierarchy](hierarchy.md) documents `HierarchyDefinition`, `HierarchicalAggregator`, `HierarchicalExplainer`, and `HierarchicalResult`.

## Visualization

- [Visualization](visualization.md) documents the importance, SHAP, SHAP-IQ interaction, and hierarchy plot helpers.

## Result types

### FeatureImportanceResult

::: xeries.core.types.FeatureImportanceResult

## Not in this release

Feature dropping and causal importance are not in this release.
