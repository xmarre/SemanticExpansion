# Blind labels for the context test of the name rows

`blind_labels.jsonl` holds plant labels for 58 images and `pair_labels.jsonl` compares 56 image pairs, by the rules of [`../place-late/README.md`](../place-late/README.md). Arms, prompts and keys were hidden for both files.

- `extra.scene_contamination` scores objects or places that do not belong to a tropical plant scene: `none`, `possible` or `clear`, with a note.
- 26 images are identical to earlier ones, and their plant labels were carried over. The contamination score is new for all images. In the pairs, `repeat_of` names the earlier pair.
- `key.json` and `pairs_key.json` map the hidden names to image ids. `verdicts.json` applies the fixed rule to confirmed plants, and `verdicts.with_probable.json` to confirmed or probable ones.
