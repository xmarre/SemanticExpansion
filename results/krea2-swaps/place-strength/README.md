# Blind labels for the intervention-strength images

`blind_labels.jsonl` holds plant labels for 58 images, with `morphology` and `target_prominence` by the rules in `docs/visual-labeling.md` and `scene_contamination` as defined in [`../place-context`](../place-context/README.md). Arms, prompts and the key were hidden.

- `technical_quality` has three values. `good`: a natural photo without visible damage. `reduced`: a painted look, flat colour patches, or too strong contrast, while all plants stay readable. `bad`: false colours or melted shapes over most of the image. `technical_quality_note` gives the reason. Quality was judged on JPEG copies at 768 px.
- `malformed` is true when shapes are melted or merged over most of the image. Such an image is weak evidence for the presence and for the absence of a plant.
- 26 images are byte-identical to images in the earlier sets. They carry the earlier labels, so they are not an independent repeat.
