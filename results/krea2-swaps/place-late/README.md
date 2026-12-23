# Blind labels for the late-step intervention images

`blind_labels.jsonl` holds plant labels for 66 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md`. `pair_labels.jsonl` compares 64 image pairs, b against the reference a. Arms, prompts and keys were hidden for both files.

- `background` and `arrangement` use the same rules as in [`../place/README.md`](../place/README.md).
- `reference` names the scene of image a. There are only two reference images, `wall` and `forest`, with 32 pairs each. Pairs with one reference are not independent.
- `added_object` is `yes` when all main objects of a stay and a conspicuous new one stands at a new place. A new plant at the place of an old one gives `no`. The note names it.
- The labeler had seen many of these images in the earlier set. Labels of repeated images are not independent of the earlier labels.
- The pairs were compared at 646 px per image. Small changes in the background can be missed.
