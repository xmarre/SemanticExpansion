# Blind labels for the intervention-strength images

`blind_labels.jsonl` holds plant labels for 58 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md` and `scene_contamination` as defined in [`../place-context`](../place-context/README.md). Arms, prompts and the key were hidden.

- `technical_quality` has three values. `good`: a natural photo without visible damage. `reduced`: a painted look, flat colour patches, or too strong contrast, while all plants stay readable. `bad`: false colours or melted shapes over most of the image. `technical_quality_note` gives the reason. Quality was judged on JPEG copies at 768 px.
- `malformed` is true when shapes are melted or merged over most of the image. Such an image is weak evidence for the presence and for the absence of a plant.
- 26 images are byte-identical to images in the earlier sets. They carry the earlier labels, so they are not an independent repeat.

`pair_labels.jsonl` compares 56 image pairs, b against the reference a, by the rules in [`../place/README.md`](../place/README.md). `reference` and `added_object` are defined in [`../place-late/README.md`](../place-late/README.md).

- There are two reference images, `wall` and `forest`, with 28 pairs each. Pairs with one reference are not independent.
- 24 pairs repeat a pair of an earlier set. `repeat_of` names it (`q`: `place-late`, `r`: `place-tokens`, `u`: `place-context`), and its label is carried over.
- The labeler had already labeled the plants in these images. The images were compared on sheets at 644 px each, so small changes in the background can be missed.
- `y004` and `y045` are damaged images. The replaced wall of `y004` is image damage and not a new scene.
- In 8 wall pairs (`z002`, `z005`, `z016`, `z024`, `z031`, `z040`, `z045`, `z047`) one pale-patterned plant is missing. They are labeled as arrangement changed in part and are borderline to kept.

The branch that ran the experiment adds `key.json` and `pairs_key.json`, which map the hidden names to image ids, `verdicts.json`, which applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` for confirmed or probable ones.
