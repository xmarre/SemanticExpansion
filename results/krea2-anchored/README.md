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
