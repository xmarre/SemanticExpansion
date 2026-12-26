# Anchored seeds over long sequences

Question: does the `anchored` mode of the ComfyUI node keep giving new valid kinds over many semantic seeds, compared
with `fixed_8` and `independent_blocks` at equal numbers of draws?

Fixed before the run:

- Prompts: the 12 saved prompts and the three scenes with two markers of `../krea2-node-hardening`.
- Seeds: 0 to 63 in order, and 64 random seeds per prompt by a fixed rule. `independent_blocks`: 0 to 63 in order.
  `fixed_8` follows from seeds 0 to 7.
- Main value: number of different valid kinds after 8, 16, 32 and 64 draws, mean over prompts, with a bootstrap over
  prompts. Names are rated blind to mode, seed and frequency.
- Also: effective number of valid kinds, share of repeated kinds, share of valid draws, time of the first and later
  seeds, equal answers in the node itself, and dependence between two markers.
- Images: seeds by the rule `image_seed`, paired by diffusion seed with the saved ordinary and `fixed_8` images.

`run.py` computes shared token paths once, alone and in the layout of the node. `computed` and `took` therefore describe
the test and not the node. The rows of kind `time` hold the times of the node.

## Result of the names

The run stopped at its time limit of 490 s. All seeds in order are complete for `anchored`, seeds 0 to 31 for
`independent_blocks`, and the random seeds for 6 of 12 prompts. Labels: `names-labels.jsonl`, one blind pass over 1,039
names. Values: `python score.py`, saved in `score.json`.

Different valid kinds per prompt, mean over 12 prompts, seeds in order:

| draws | `fixed_8` | `independent_blocks` | `anchored` |
|---:|---:|---:|---:|
| 8 | 5.0 | 5.0 | 5.0 |
| 16 | 5.0 | 7.8 | 7.8 |
| 32 | 5.0 | 11.0 | 11.9 |
| 64 | 5.0 | not measured | 16.8 |

- `anchored` minus `fixed_8` at 64 draws: 11.8 kinds (95% of the bootstrap over prompts: 8.4 to 15.6).
- `anchored` minus `independent_blocks` at 32 draws: 0.9 kinds (-1.1 to 3.1). No difference is shown.
- Valid draws: 65% in the pool of 8, 72% `anchored`, 68% `independent_blocks`.
- Saturation: the second 32 draws add 4.9 kinds, the first 32 give 11.9. The effective number after 64 draws is 11.8.
  63% of the valid draws repeat a kind. The number of kinds after 64 draws lies between 9 and 32, by prompt.
- Random seeds behave like seeds in order: 19.5 against 21.2 kinds on the same 6 prompts.
- Two markers: 62 to 64 different pairs of names in 64 seeds. No dependence between the two names is shown (shuffle
  test, p = 0.41, 1.00 and 0.95).
- Times in the node, 4 prompts: 1.06 s for the first random seed, 0.32 and 0.48 s for the next two. A next seed costs
  more when its place in the ladder is higher than all before, because the shorter ladder is then extended.
  `independent_blocks`: 0.78 to 0.87 s for every seed.
- The node gave the same name again for 12 of 12 random seeds, in another order and with other caches.

Limits: one rater. A second rater agreed on valid or not valid for 88% of 203 shared names. Names are no proof that the
image model can draw the kind.
