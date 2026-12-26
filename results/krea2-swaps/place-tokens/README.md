# Blind labels for the token-set intervention images

`blind_labels.jsonl` holds plant labels for 66 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md`. Arms, prompts and the key were hidden.

- 26 images are byte-identical to images in [`../place-late`](../place-late/README.md). They carry the earlier labels, so they are not an independent repeat.
- Leaves with puckered, net-veined surfaces in a banana-like position are recorded in `note`. They fit the leaf surface of cacao, but leaves alone never count as cacao.

`pair_labels.jsonl` compares 64 image pairs, b against the reference a, by the rules in [`../place/README.md`](../place/README.md). `reference` and `added_object` are defined in [`../place-late/README.md`](../place-late/README.md).

- There are two reference images, `wall` and `forest`, with 32 pairs each. Pairs with one reference are not independent.
- 24 pairs repeat a pair of the earlier set. `repeat_of` names it, and its label is carried over.
- The labeler had seen the plant labels of these images. The pairs were compared at 666 px per image, so small changes in the background can be missed.
- `added_object` is no evidence for the target plant.

The branch that ran the experiment adds `key.json` and `pairs_key.json`, which map the hidden names to image ids, `verdicts.json`, which applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` for confirmed or probable ones.
