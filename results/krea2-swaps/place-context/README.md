# Blind labels for the context-transfer images

`blind_labels.jsonl` holds plant labels for 58 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md`. Arms, prompts and the key were hidden.

- `scene_contamination` marks objects or places that do not belong to a tropical plant scene: `none`, `possible` or `clear`. `scene_contamination_note` names the object. `possible` also covers objects whose kind is not decided and that could belong to the scene, for example a greenhouse roof.
- 26 images are byte-identical to images in [`../place-late`](../place-late/README.md) or [`../place-tokens`](../place-tokens/README.md). They carry the earlier plant labels, so they are not an independent repeat. `scene_contamination` is new for all images.
- Orchids that are not moth orchids are listed in `extra.plants` as Orchidaceae and described in `note`. They do not count as moth orchid.

`pair_labels.jsonl` compares 56 image pairs, b against the reference a, by the rules in [`../place/README.md`](../place/README.md). `reference` and `added_object` are defined in [`../place-late/README.md`](../place-late/README.md).

- There are two reference images, `wall` and `forest`, with 28 pairs each. Pairs with one reference are not independent.
- 24 pairs repeat a pair of an earlier set. `repeat_of` names it (`q`: `place-late`, `r`: `place-tokens`), and its label is carried over.
- The labeler had already labeled the plants in these images. The images were compared on sheets at 500 to 670 px each, so small changes in the background can be missed.

The branch that ran the experiment adds `key.json` and `pairs_key.json`, which map the hidden names to image ids, `verdicts.json`, which applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` for confirmed or probable ones.
