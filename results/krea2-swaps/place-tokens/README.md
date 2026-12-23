# Blind labels for the token test inside the model

`blind_labels.jsonl` holds plant labels for 66 images and `pair_labels.jsonl` compares 64 image pairs, by the rules of [`../place-late/README.md`](../place-late/README.md). Arms, prompts and keys were hidden for both files.

- 26 images and 24 pairs are identical to those of the late-step set, and their labels were carried over. In the pairs, `repeat_of` names the earlier pair.
- `added_object` marks a conspicuous object at a new place and is no evidence for the target plant.
- `key.json` and `pairs_key.json` map the hidden names to image ids. `verdicts.json` applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` to confirmed or probable ones.
