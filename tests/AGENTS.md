# AGENTS.md — tests/

Overrides for the test tree. Root [`AGENTS.md`](../AGENTS.md) still applies.

## Commands

```bash
uv run pytest tests -v --cov=xeries --cov-report=xml -m "not slow and not integration"
uv run pytest tests -v -m "integration" --tb=short
uv run pytest tests/test_notebooks.py -v -m "notebook and not slow" --tb=short
uv run pytest tests/test_notebooks.py -v -m "notebook and slow" --tb=short
```

CI unit tests use the first command. There is no coverage fail-under today; coverage XML is uploaded to Codecov.

## Always

- Mark slow tests `@pytest.mark.slow`, integration tests `@pytest.mark.integration`, and notebook tests `@pytest.mark.notebook`.
- For a new public symbol, land a contract test that asserts input validation, output shape/type, and one correctness property.
- Keep assertions that encode the contract. If a test must change, say why in the PR.
- Done when the CI selections above pass and new behaviour has a matching test.

## Ask first

- Changing markers, coverage config, or the CI selection `-m "not slow and not integration"`.
- Adding a new marker.

## Never

- Skip, xfail, or weaken a failing test to get CI green.
- Import modules that are not installed in the CI extra set for that job.
