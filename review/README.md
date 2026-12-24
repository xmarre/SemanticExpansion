# SemanticExpansion — Independent Scientific, Architectural, and Engineering Review

This branch (`review/gemini-independent-audit`) contains an isolated, read-only independent review of the `SemanticExpansion` repository. No existing research branches (`main` or PRs 1–4) were modified.

## Exact Revisions Reviewed

| Ref | Branch | Verified HEAD SHA | Role |
| --- | --- | --- | --- |
| `main` | `main` | `8734f9e63299a5954f6d10fab2dc33dd4fd71612` | Base branch |
| PR 1 | `xmarre/project-thread-7alo1g` | `7971190b15c97668475519319575a45552c7918a` | Research foundation, contracts, concept lists, judge, blind labels |
| PR 2 | `xmarre/project-thread-17kxk3` | `022938d1bccc36caa74be8d139dd116226ebc124` | Krea 2 baseline runner and coverage experiments |
| PR 3 | `xmarre/project-thread-xf9uyd` | `494afbaf7e5891f0b87376d0b8191d5bed98b5c7` | Conditioning architecture, activation interventions, causal experiments |
| PR 4 | `xmarre/project-thread-chm6kh` | `995da36444f6499778af58a763e6ef8cbe65137f` | Scene repetition, setting/early-composition checks, latent-kinds readout |

Review branch base: PR 4 head (`995da36444f6499778af58a763e6ef8cbe65137f`). PR 3 and PR 1–2 artifacts were inspected independently at their exact SHAs.

## Directory Layout

- `review/INDEPENDENT_REVIEW.md` — Complete review deliverable (Sections I–XI) *(in progress)*.
- `review/scripts/` — Pure-Python CPU diagnostic and statistical reproduction scripts *(in progress)*.
- `review/tests/` — Executable synthetic counterexamples and defect reproduction tests *(in progress)*.

## Scope & Constraints

- CPU-only verification using Python 3.12 standard library (no GPU runs, no model weight downloads, no package installation).
- Generated image files (`.png`/`.jpg`), checkpoints, and raw `.pt` state tensors are not stored in the repository and could not be independently inspected.
