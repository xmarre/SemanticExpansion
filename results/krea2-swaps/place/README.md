# Blind labels for the intervention-location images

`blind_labels.jsonl` holds plant labels for 50 images in the `visual_label` format. `pair_labels.jsonl` compares 48 image pairs, b against the reference a. Arms, prompts and keys were hidden for both files. The labeler is one model, and it made the plant labels first.

Rules for the pairs:

- `background`: scenery and light without the plants. `kept`: same setting and light. `changed_in_part`: same kind of setting with some fixed parts at the same place. `replaced`: another setting, or none of the reference background is visible.
- `arrangement`: position and size of the main objects, whatever they are. `kept`: the main objects stay, and a different plant at the same place and size also counts. `changed_in_part`: some main objects stay, and a conspicuous one is added, removed or resized. `replaced`: the main layout is different.
- The pairs contain only two different reference images. Repeated comparisons with one reference are not independent.
- The pairs were compared at 490 px per image. Small changes in the background can be missed.
