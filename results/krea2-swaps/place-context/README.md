# Blind labels for the context-transfer images

`blind_labels.jsonl` holds plant labels for 58 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md`. Arms, prompts and the key were hidden.

- `scene_contamination` marks objects or places that do not belong to a tropical plant scene: `none`, `possible` or `clear`. `scene_contamination_note` names the object. `possible` also covers objects whose kind is not decided and that could belong to the scene, for example a greenhouse roof.
- 26 images are byte-identical to images in [`../place-late`](../place-late/README.md) or [`../place-tokens`](../place-tokens/README.md). They carry the earlier plant labels, so they are not an independent repeat. `scene_contamination` is new for all images.
- Orchids that are not moth orchids are listed in `extra.plants` as Orchidaceae and described in `note`. They do not count as moth orchid.
