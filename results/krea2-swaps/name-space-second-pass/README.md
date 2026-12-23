# Second labeling pass on name-space images

Exploratory labels for 72 Krea 2 Turbo images, one JSON object per line. The
format differs from the `visual_label` schema, because the plants are not limited
to the listed concepts.

- `plants`: each plant identified to a genus or a clear family-level kind, with
  `level`, `rank`, `tropical` and `main`. `Polypodiopsida` stands for ferns and
  uses rank `family`, although it is a class.
- `Musaceae or Strelitziaceae` is the tall banana-like plant. Its family is not
  decided, so an image with it as main plant has the state `real_unidentified`.
- `main_plant_state`: `real_identified`, `real_unidentified`, `hybrid`, `not_real`.
- `default_scene`: the image shows mainly the tall banana-like plant with foliage.

The labeler is the same model as in the first pass and recognized most images.
Agreement between the passes is therefore not independent confirmation.
