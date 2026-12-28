## Summary

- Linked issue or spec:
- What changed:
- Constitution Check "Needs justification" items (or none):

## Author checklist

- [ ] Diff matches the linked issue or spec and stays inside `xeries`
- [ ] Public-surface changes cite `specs/NNN-<slug>/`
- [ ] New public symbols have a contract test and type annotations
- [ ] `uv run ruff check src tests`, `uv run ty check src`, and pytest pass locally
- [ ] CI workflow, markers, and assertions are unchanged, or the PR explains the change

## Reviewer: 3-minute walkthrough

Human reviewer completes [`docs/pr-walkthrough.md`](../docs/pr-walkthrough.md). Comments stay advisory during the pilot in [`docs/review-pilot.md`](../docs/review-pilot.md).

1. **Scope and intent:** diff matches the linked issue/spec and has not drifted across packages, docs, or config.
2. **Test and CI integrity:** workflows, assertions, skipped tests, and coverage reporting still protect the change. Flag weakened checks.
3. **High-confidence code:** challenge public API, validation, and error paths. Generated code does not self-certify.
4. **Blockers vs polish:** logic, security, and races block. Prefix style with `Nit:` or `Optional:`.
