# Branch relations and integration

Five draft pull requests hold the project. This document records how they relate, which shared files drifted, and in which order they can be integrated. Nothing has been merged into `main`.

## Topology

```
main
└── PR 1  contracts, concept lists, judge, visual labels
    └── PR 2  generation backend, baselines, gap results
        ├── PR 3  interventions and architecture notes
        │   └── PR 5  learned semantic slots
        └── PR 4  scene, setting and readout analyses
```

PR 3 and PR 4 are siblings. Both take PR 2, and neither contains the other. PR 5 builds on PR 3.

## Divergence at the reviewed revisions

Commits in the column branch that the row branch lacks, at `7971190`, `022938d`, `494afba` and `995da36`:

| | PR 1 | PR 2 | PR 3 | PR 4 |
|---|---|---|---|---|
| **PR 1** | – | 49 | 115 | 62 |
| **PR 2** | 8 | – | 78 | 25 |
| **PR 3** | 8 | 12 | – | 25 |
| **PR 4** | 25 | 29 | 95 | – |

A count in the upper right is normal, because later branches build on earlier ones. **The lower left is the problem:** a branch that lacks commits of its own base works with old rules.

| Shared state | Drift | Consequence |
|---|---|---|
| `docs/visual-labeling.md` | PR 4 held an older version without `morphology`, `target_prominence` and equal rank of both label readings | Documents on PR 4 ranked confirmed labels first |
| Schemas, `records.py`, `evaluation-protocol.md`, `research-contracts.md` | Equal on all branches | None |
| Gap-check and second-gap-check results | Older text on PR 3 and PR 4 | The statement on the two readings was missing |
| Human check, second labeler, phrase check | Missing in part on PR 3 and PR 4 | Conclusions could be drawn without known limits of the labels |
| `experiments/latent-components.json` and `components.py` on PR 3, results and `latent_kinds.py` on PR 4 | Code and data of one measurement on siblings | No single branch reproduces it from the start |

The labels themselves were always written on PR 1 with the current rules, so no label set follows an old one.

## Rules against stale contracts

1. **One owner.** Shared files change only on PR 1. Other branches take them unchanged.
2. **Downward only.** Changes flow PR 1, PR 2, then PR 3 and PR 4, then PR 3 to PR 5, by merge commits. No branch is rebased, so commit hashes in documents stay valid.
3. **Version before a run.** Every new plan names the contract version. The runner compares it with the branch and checks the hashes of all shared files before it loads a model ([contracts](research-contracts.md#contract-version)).
4. **One revision for a run.** A run starts from a committed revision of one branch that contains all of its code. A run never combines files from two branches by hand.
5. **Results name their revision.** A result on one branch that uses code of another one gives the commit of that code.

A branch passes when `python -m semantic_expansion.contract files` prints `ok` and its version equals that of PR 1.

## State after the corrections

| Branch | Revision | Contract | Lacks from PR 1 | Lacks from PR 2 |
|---|---|---|---|---|
| PR 2 | `d360d08` | 2.1 | Contracts 2.2 to 2.4, documents | – |
| PR 3 | `5c0bd33` | 2.1 | The same | `d360d08` |
| PR 4 | `9641ca4` | 2.1 | The same | `d360d08` |
| PR 5 | `3a95893` | 2.3 | Contract 2.4, documents | `d360d08` |

- A plan for contract 2.1 stays valid in every later 2.x version. A plan for a later version stops on a branch with an older one.
- **Older literature matrix.** PRs 2 to 5 hold 30 lines of `docs/literature/literature-matrix.md`, and PR 1 holds 90, with the corrected claims. They also lack `docs/architecture/adapter-routes.md` and the adjudication. Read these on PR 1 until the next merge.
- Two conflicts had to be resolved on the dependent branches: three `README.md` files in `results/krea2-swaps/` (the version of PR 1 holds) and `semantic_expansion/baseline.py` (PR 4 keeps its `scene-settings` profile beside the sampling arms of PR 2).
- PRs 2 and 3 refuse a new plan without an `evaluation` block. The baseline runner of PR 2 does so from `d360d08`: `run` accepts such a profile only if it is on the list `FINISHED`. The profiles `core` and `full` therefore cannot run until they have a block.
- **Trial join of all five branches at these revisions, with contract 2.3 of PR 1:** no conflict in text. The file check, the seed check and the plan of PR 5 pass. 349 tests pass, 3 are skipped and one fails.
- **The failing test shows a conflict in content.** `test_every_profile_is_finished_or_has_an_evaluation` finds the finished profile `scene-settings` of PR 4, which the list of PR 2 does not know. PR 4 adds it to `FINISHED` in `semantic_expansion/baseline.py` when it merges PR 2.

## Order of integration

1. Bring the current contract into PR 2, then into PR 3 and PR 4, then from PR 3 into PR 5, and resolve conflicts on the dependent branch.
2. Run the tests of each branch and the file check.
3. Merge PR 1 into `main`, then PR 2, PR 3, PR 4 and PR 5. GitHub changes the base of a dependent pull request when its base branch is deleted after the merge. If the branch is kept, the base is changed by hand on the pull request.
4. Use merge commits. A squash gives the shared commits new hashes. The dependent branches would then show them again as conflicts, and cited commits would leave the history of `main`.
5. Before PR 4 is merged, bring in `main` with PR 3. This puts the code and the data of the readout on one branch for the first time. Run all tests there.

The merges into `main` need the owner's decision. An experiment does not need them: it needs step 1 on the branch that runs it.

## What stays separate

- PR 3 and PR 4 are not joined now. Neither needs the code of the other for a new run, and a joint branch would mix two owners.
- The branch `review/gemini-independent-audit` starts from PR 4 and holds the review, its scripts and tests. It is kept unchanged as a record and is not merged. The [adjudication](reviews/independent-review-adjudication.md) contains what the project takes from it.
