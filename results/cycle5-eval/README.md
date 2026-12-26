# Membership policy and aligned planner geometry

## Reproducible findings

Run `python results/cycle5-eval/audit_cycle4.py` from the repository root. The script replays the [Cycle 4 ledger](../cycle4-eval/stage1_raw.jsonl) without GPU work.

- The historical selector changed 15 of 80 draws across seeds 0–7 and 30 of 160 across seeds 0–15. Its image comparison includes only those first 15 changed pairs.
- The [runner](../cycle4-eval/run_c4_stage1.py) measured full-string scores on the first 60 distinct check requests. It copied cached values into `cm` thereafter. Both the [scorer](../cycle4-eval/score_c4_stage1.py) and [image selection](../cycle4-eval/run_c4_stage2.py) use `cm_cached`. For garden tool seed 15 the score for Garden ruler changes from −2.7493 to +1.0005 with full tokenization. This example falls outside the image subset. Missing retries and unmeasured scores prevent full reconstruction from the ledger.
- The experiment used the initial unchecked pool to construct all exclusions. [PR 35](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/af1c97c36d49dc83f60da060b145aad7153036ef/krea2_semantic_expand.py) uses the selected entries to construct later exclusions. Seven of ten prompts had an early replacement. Under the historical scores this exposes 30 of 80 positions and 60 of 160 positions to potentially different exclusions. These counts measure exposure only.

A score parity check on four inputs verifies those individual scores. Establishing node effectiveness requires comparing complete generated pools and the actual conditioning tokens. Preserve separate counts for name validity, recognized identity, category compliance and all protected conditions. A changed-pair sample can measure paired differences for additive outcomes if all other conditioning is identical. Counting unique valid visual kinds also requires knowing which kinds occur among the unchanged images.

## Planner geometry

[PR 36](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/pull/36) checks growth after intermediate sizes are aligned to 16 pixels. A bound on total growth alone admitted the following plans above a 3× area limit. Dimensions are width × height. The revised plans use the same 2.0 MP request and 20% area allowance.

| Output | Earlier planner | Largest transition | Revised planner | Largest transition |
|---|---|---:|---|---:|
| 3552 × 5328 | 1184 × 1776 | 3.0081× | 1200 × 1792 | 2.9793× |
| 4352 × 4352 | 1456 × 1456 | 3.0146× | 1472 × 1472 | 2.9636× |
| 3744 × 5616 | 1248 × 1872 | 3.0119× | 1248 × 1888 | 2.9996× |

All three retain two refinement stages. At 4096 × 4096 with 3.5 MP and a 4× limit, the selected planner remains 2048 × 2048. Geometry alone establishes neither runtime nor visual quality.

## Provisional observations awaiting primary records

The run summary reports 32 changed pairs among 80 production draws, with 40 new images and 24 reused images. The 4096² bridge comparison reportedly showed double edges in both one-stage and two-stage outputs. The independent-noise and larger-planner arms reportedly reduced the periodic grid. Treat these as separate artifacts. An intact planner and affected finals would locate the onset somewhere downstream of the planner, including enlargement, refinement and decoding. They would not identify the responsible operation.

The production ledger, blind ratings and key, final 4096² control records and crops are required to verify these observations. No production effect estimate or new default follows from this audit.
