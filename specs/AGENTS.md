# AGENTS.md — specs/

Overrides for Spec-Driven Development artefacts. Root [`AGENTS.md`](../AGENTS.md) still applies. Layout details live in [`specs/README.md`](README.md).

## Always

- Give each feature a numbered folder `specs/NNN-short-slug/`.
- Author `spec.md` from `.specify/templates/spec-template.md`. New specs also need `plan.md` (with the Constitution Check) and `tasks.md` before implementation.
- Keep Backfilled specs (`001`–`007`) accurate to `main`. A redesign needs a follow-up spec.
- Cite the Backfilled spec in the commit message when a mechanical refactor preserves the public surface.
- Record Home repo `xeries` on new specs. Specs owned by `xeries-bench` stay in that repo.
- Copy templates with `cp .specify/templates/spec-template.md specs/NNN-short-slug/spec.md` (same pattern for `plan.md` and `tasks.md`).
- Done when the folder has the required files and the Constitution Check has a verdict for every principle.

## Ask first

- Adding a roadmap row. That change goes through a PR to `xeries-governance`.
- Changing a Backfilled spec's described behaviour.
- Opening `008-shapiq-explainer` or another planned row: confirm the roadmap status first.

## Never

- Edit `.specify/templates/` from this repo.
- Start implementation of a new public symbol before `tasks.md` exists and the contract-test task is listed first.
- Copy bench harness specs (`009`, `014`) into this folder.
- Treat a missing Constitution Check verdict as a passed gate.
- Put runtime implementation code in `specs/`. Keep code in `src/` and `tests/`.
