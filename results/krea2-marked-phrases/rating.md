# Rating of 24 pictures

The pictures belong to three texts: `garden`, `study` and `market`. `scenes.json` holds the texts, a numbered list of phrases for each text, and 8 conditions (`c1` to `c8`). Look at every picture yourself, also enlarged in parts where objects are small. Judge only what you see. Do not guess from the text.

## First pass

Write one JSON line for each picture to `pass1.jsonl`:

    {"image": "...", "scene": "garden|study|market", "phrases": {"0": ["yes", "red sun dress with straps"], ...}, "conditions": {"c1": "met", ...}, "extra": ["..."], "merged": ["..."], "coherent": true, "photo": true, "note": ""}

- `phrases`: every number of the scene. First value:
  - `yes`: an object that fits the phrase is visible.
  - `unclear`: something is there, but it may not be this object.
  - `no`: the object is missing although the picture shows the place where it should be, or could be.
  - `small`: too small, cut off or hidden, so it cannot be judged.
  Second value: the most specific kind that you can recognize, in a few words. Empty for `no` and `small`. If you see only the general category, write the category.
- If a phrase occurs twice, the lower number is the first in the text. If only one object is visible, the other number is `no`.
- `conditions`: `met`, `not met` or `unclear`. Counts must be exact.
- `extra`: clear objects that the text does not ask for and that draw attention, and objects of the text that are drawn once more than asked. Ordinary background of such a place is not extra. One entry for each object.
- `merged`: two objects of the text that became one object, or one object with the parts of two. One entry for each case.
- `coherent`: false only if the arrangement as a whole is broken, for example impossible space, or a large object that breaks apart.
- `photo`: false if the picture looks drawn, painted or rendered.

After the last picture, look at all pictures of one scene again and use the same limits for all of them. Then stop. Do not change the file later.

## Second pass

Only after the first file is fixed. `pairs.json` gives two names `A` and `B` for the phrases of each picture. Write one JSON line for each picture to `pass2.jsonl`:

    {"image": "...", "names": {"0": "A", "1": "neither", ...}}

- `A` or `B`: the object of this phrase clearly shows this name and not the other.
- `both`: both names fit equally well, for example because one contains the other.
- `neither`: the object is there and shows neither name, or it is missing.
- `small`: cannot be judged.

A name counts only if its visible marks are there. The general category is not enough.
