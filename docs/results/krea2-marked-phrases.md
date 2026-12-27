# Krea 2 Turbo with 24 to 28 marked phrases in one prompt

**Marking every phrase works in the three tested scenes. About 69% of the chosen names are visible, against 12% by chance in the plain images. All 192 unmarked conditions are met and all 24 images are coherent photographs. The main cost is that about 3% of the marked objects disappear, mostly with a few unsuitable names.**

Protocol, fixed before any name or image: [krea2-marked-phrases](../experiments/krea2-marked-phrases.md). Node `e845f03`, 1536x1024, 8 steps, `anchored`, both optional checks off. Two fresh blind raters for the images, two others for the names. The scoring was committed before the key was opened.

Sheets: [garden](../../results/krea2-many-markers/sheets/garden.jpg), [study](../../results/krea2-many-markers/sheets/study.jpg), [market](../../results/krea2-many-markers/sheets/market.jpg).

## Fixed verdicts, equal for both raters

| Rule | Result |
|---|---|
| Marking everything is acceptable | **yes** |
| Interference | no |
| Names work | **yes**, in all three scenes |
| Dilution of the first four names by the others | no |
| Second part with names in parentheses | not needed, not drawn |

## The seven points

| Point | Rater A | Rater B |
|---|---:|---:|
| Phrases processed | 158 of 158 | |
| Usable names, first answer / after repair | 150 of 158 / 158 of 158 | |
| Names that are valid kinds of their phrase | 82% | 82% |
| Names visible: all marked / same names in the plain images | 69% / 13% | 68% / 12% |
| Same, valid names only | 76% / 13% | 76% / 12% |
| Unmarked conditions met: all marked / plain | 100% / 100% | 100% / 100% |
| Coherent photographs | 24 of 24 | 24 of 24 |
| Phrases with a visible object: all marked / plain | 94.1% / 97.0% | 94.2% / 96.3% |
| First four names visible: all marked / only four inserted | 79% / 79% | 71% / 75% |
| Extra objects for each image: all marked / plain | 2.0 / 1.5 | 1.7 / 1.3 |

Values are means over six pairs of scene and diffusion seed. The rate of the names of the other semantic seed in the same images is 10%, so the images follow their own choice and not a general shift.

By scene, names visible with all marked against plain, rater A: garden 61% / 9%, study 79% / 16%, market 68% / 13%.

## What gets lost

This part was formed after the results.

- **Missing objects:** both raters count 10 in the 12 fully marked images, in 316 places. In the 6 plain images they count 0 and 1. The same object is often missing with both diffusion seeds: the jewelry with *Tropical butterfly pin*, the drink with *Palm wine*, the cheese with *Rennbuche*. So the name matters more than the diffusion seed.
- **Invented names rarely show:** 5 or 6 of 24 cases, valid names 188 of 245. They usually leave the ordinary object in place.
- **Small or hidden details fail:** pen, spectacles, bird species, exact plant species, mountain and settlement names. Large objects with clear shapes work: dog breeds, vehicles, instruments, roofs, lamps, fruit.
- **The number of extra objects rises slightly** (+0.5 and +0.3). It also rises with only four names (+0.5 and +0.8), so it does not grow with the number of names here.

## Speed and repair

Measured with the same node, details in [the record](../../results/krea2-many-markers/README.md).

| Marked phrases | First run | New semantic seed | Same seed again |
|---:|---:|---:|---:|
| 1 | 1.8 s | 0.2 s | 0.01 s |
| 8 | 1.5 s | 0.3 to 1.7 s | 0.01 s |
| 16 | 2.8 s | 0.4 to 1.0 s | 0.01 s |
| 32 | 6.6 s | 0.7 to 1.9 s | 0.01 s |
| 51 | 10.8 s | 1.2 to 3.3 s | 0.01 s |

Over 1,580 selected names, 44 first answers (2.8%) were unusable. All were repaired. Without repair, a prompt with 25 independent phrases would keep at least one unexpanded phrase in about half of the images.

## Reading

- **No maximum number has to be recommended below 28 phrases and 373 text rows.** Longer prompts were not tested.
- **Repair of an answer and quality of a name are different things.** Every phrase now receives a name, but 18% of the names are not valid.
- **The order matters for effort:** the bottleneck is now the fit of the names and the drawing of small details, not the count of phrases.

## Limits

Three scenes, two diffusion seeds, two semantic seeds. The conditions were easy: every image met all of them, so they could not show a small loss. A material that cannot be seen was judged by its visible part only. Some names fit every image of a scene (*Wicker basket*, *Truck*). The plain images account for this. All raters are one model family, and the second pass followed the first in the same context. No arm with neutral words of equal length was tested. Rater agreement: 98% for objects, 96% for names in images, 96% for the validity of names.

Files: `results/krea2-marked-phrases/` (labels, key, names, instructions, `score.py`, `score.json`).
