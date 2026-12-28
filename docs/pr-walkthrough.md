# 3-minute PR walkthrough

Human reviewers run this checklist on every `xeries` pull request. Keep the pass to about three minutes. An agent may draft notes, but a human confirms the findings. Generated code does not certify itself.

Review comments from this walkthrough stay **advisory**. Do not treat them as merge gates until [`review-pilot.md`](review-pilot.md) records 50 walkthrough reviews and 80%+ acceptance.

## 1. Scope and intent (about 45 seconds)

- Read the linked issue or spec and the PR description.
- Confirm the diff matches that intent.
- Flag drift into unrelated packages, docs-only files mixed with runtime changes, CI/config edits that the issue did not ask for, or sibling-repo work that belongs in `xeries-bench` or `xeries-dashboard`.
- Confirm public-surface changes cite a spec under `specs/`.

Stop and request a split PR if the diff has more than one intent.

## 2. Test and CI integrity (about 45 seconds)

Inspect these before reading application logic:

- `.github/workflows/` for removed jobs, loosened commands, or skipped steps.
- Test assertions for deletions, weaker checks, or new `skip` / `xfail` without a reason.
- Coverage reporting (`--cov=xeries`). There is **no coverage fail-under** today; a drop in reported coverage is still a review signal.
- Imports for packages that the job does not install.

A weakened check is a blocker.

## 3. Interrogate high-confidence code (about 60 seconds)

Read the paths where generated code often sounds most assured:

- Public API signatures and `__init__.py` exports.
- Input validation and type boundaries.
- Error paths, empty inputs, and shape mismatches.
- Numeric edge cases (seeds, NaNs, empty series groups).

Ask for a failing example or a test when the explanation is confident and the diff is thin. Do not accept "the agent verified this" as evidence.

## 4. Separate blockers from polish (about 30 seconds)

- **Blocking:** logic defects, security issues, race conditions, constitution violations, weakened tests or CI, public API breaks without a spec.
- Prefix style and preference comments with `Nit:` or `Optional:` so they do not hide risk.

Leave the review with a clear merge recommendation: approve, request changes, or ask a blocking question.

## After the review

Record the PR in [`review-pilot.md`](review-pilot.md): date, PR number, walkthrough completed (yes/no), blocker count, and whether any repeated comment would be acceptable as a future rule.
