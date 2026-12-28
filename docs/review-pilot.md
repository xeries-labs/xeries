# Review-comment pilot (`xeries`)

This log tracks the advisory PR walkthrough on `xeries` only. Sibling repos adopt the same walkthrough after this pilot clears.

## Rules

- Count a review when a human completes [`pr-walkthrough.md`](pr-walkthrough.md) on a `xeries` pull request.
- Count new walkthrough reviews going forward. Do not replay historical PRs to fill the quota.
- Keep every walkthrough comment advisory. Existing CI, hooks, and constitution checks stay in force; this pilot does not add merge gates.
- After **50** walkthrough reviews, compute acceptance for each repeated comment that someone proposes as a rule:
  - **Accepted:** the author or a maintainer agrees the comment is correct and useful as standing guidance.
  - **Rejected:** the comment was wrong, noisy, or already covered by CI / the constitution.
- Graduate a repeated comment into the repository `AGENTS.md` or a CI gate only when the pilot has 50 reviews **and** that comment's acceptance is **80% or higher**.
- Soft or hard merge gates wait for the same bar.

## How to log a review

Append one row per completed walkthrough. Keep notes short.

| Date | PR | Walkthrough | Blockers | Proposed rule? | Accepted? | Notes |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |

## Tally

- Walkthrough reviews completed: 0 / 50
- Repeated comments under consideration: none
- Graduation status: advisory only
