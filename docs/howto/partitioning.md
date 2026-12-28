# Partition a feature table

A partitioner turns a feature DataFrame into one integer group label per row. Conditional permutation shuffles a feature only inside a group.

`ManualPartitioner` uses a mapping you supply. `TreePartitioner` fits a decision tree to the feature of interest and uses the leaf ids as groups (cs-PFI). The series id may be a column or a MultiIndex level.

```python
import pandas as pd

from xeries import ManualPartitioner, TreePartitioner

X = pd.DataFrame(
    {
        'lag_1': [1.0, 1.2, 5.0, 1.1, 0.9],
        'lag_2': [0.8, 1.0, 4.7, 1.0, 0.7],
    },
    index=pd.MultiIndex.from_arrays(
        [
            ['MT_001', 'MT_001', 'MT_002', 'MT_003', 'MT_003'],
            pd.date_range('2024-01-01', periods=5, freq='D'),
        ],
        names=['level', 'date'],
    ),
)

manual = ManualPartitioner(
    {'MT_001': 'group_A', 'MT_002': 'group_B', 'MT_003': 'group_A'},
    series_col='level',
)
manual_groups = manual.fit_get_groups(X, feature='lag_1')

tree = TreePartitioner(max_depth=4, min_samples_leaf=0.05, series_col='level', random_state=0)
tree_groups = tree.fit_get_groups(X, feature='lag_1')
```

Pass either object as `partitioner=` on `ConditionalPermutationImportance`. With `strategy='auto'` and no partitioner, that explainer builds a `TreePartitioner` itself.

Notebooks: [basic usage](../examples/quickstart/01_basic_usage.ipynb) (manual groups) and [TreePartitioner](../examples/conditional_permutation/04_tree_partitioner.ipynb).

API: [Partitioners](../api/partitioners.md).
