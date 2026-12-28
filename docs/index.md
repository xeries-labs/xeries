# xeries manual

This is the manual for the `xeries` library. It documents the public API that ships in this release: install it, then follow a guide, a notebook, or the API pages.

## Install

```bash
pip install xeries
```

With uv:

```bash
uv add xeries
```

The skforecast adapter is an extra:

```bash
pip install xeries[skforecast]
```

## In this release

Shipped: partitioners, conditional permutation importance, conditional SHAP, scikit-learn and skforecast adapters, hierarchical rollup, and plots.

SHAP-IQ, feature dropping, and causal importance are not in this release.

## Read next

- [Getting started](getting-started.md) covers installation and the first explainer calls.
- [How-to guides](howto/index.md) show the smallest working call for each shipped workflow.
- [Examples](examples/README.md) are the notebooks under `examples/`.
- [API reference](api/reference.md) is the mkdocstrings listing of the public surface.
