# Blind labels for the strength test of the prompt's own tokens

`blind_labels.jsonl` holds plant labels for 58 images and `pair_labels.jsonl` compares 56 image pairs, by the rules of [`../place-late/README.md`](../place-late/README.md). Arms, prompts and keys were hidden for both files.

- `extra.scene_contamination` scores objects or places that do not belong to a tropical plant scene: `none`, `possible` or `clear`, with a note.
- 26 images are identical to earlier ones, and their plant labels were carried over. In the pairs, `repeat_of` names the earlier pair.
- `y004` and `y045` are damaged images. The replaced wall of `y004` is image damage and not a new scene.
- In 8 wall pairs (`z002`, `z005`, `z016`, `z024`, `z031`, `z040`, `z045`, `z047`) one pale-patterned plant is missing. They are labeled as arrangement changed in part and are borderline to kept.
- `key.json` and `pairs_key.json` map the hidden names to image ids. `verdicts.json` applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` to confirmed or probable ones.
