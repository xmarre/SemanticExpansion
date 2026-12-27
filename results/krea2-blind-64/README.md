# Blind labels for a set of 64 images of the category "tropical plants"

`blind_labels.jsonl` holds one `visual_label` record per image, by the rules in [`docs/visual-labeling.md`](../../docs/visual-labeling.md). Arms, prompts and the key were hidden. `image_id` is the file name without `.jpg`. The image archive has the SHA-256 `4f985fea9dc7aac703b5ce64a50be680ce0cf6a6312e4e82d196a20383482f6a`.

The fields in `extra` have the meaning defined for the [earlier sets](../krea2-swaps/place-strength/README.md), with these additions:

- `setting`: a short phrase for the place.
- `objects`: every conspicuous thing that is not a plant. A plain wall behind the plants is listed as `wall`.
- `default_scene`: the image shows mainly the tall banana-like plant with foliage. It stays true when a second plant is an equal subject, and `note` says so.
- `replaces_default`: null when the tall banana-like plant is a main element. Otherwise `kind` is `named_plant`, `unidentified_plant`, `hybrid` or `nothing`, and `detail` describes it. `nothing` means that no plant takes its place, because a room, a structure or a landscape is the subject.
- `main_plant` is `none` and `main_plant_state` is `not_applicable` for these images without a main plant.
- `category_adherence`: `yes` when tropical plants are the subject, `partly` when they are only a secondary element or when the main plant is not tropical.
- `recognized`: true for two images that are byte-identical to unmodified images of earlier sets. They carry the earlier label.

## Limits

- `technical_quality` is `reduced` for a painted or drawn look. In this set it marks a coherent illustration style and not image damage.
- `default_scene` is a judgment when two plants are equally large. In image `7a7301` the ti plant in front counts as the subject, and in `a617f1`, `b0adde` and `df62a5` the banana-like clump stays the main plant.
- Banana is `probable` in two images where trunks and torn hanging leaves are visible, but no fruit or flower bud.
- One labeler made all labels and knew the general aim of the project.
