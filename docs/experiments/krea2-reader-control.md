# Protocol: does the reader keep an exact kind, and do the flow pictures look like their nearest trained kinds?

**Status: done, [result](../results/krea2-reader-control.md). The text below was fixed before the first image.** Plan: [`reader-control.json`](../../experiments/reader-control.json). Code: `semantic_expansion/slots/reader_images.py`. Exploratory. One run, 18 images, at most 5 GPU minutes with loading. No training.

The [images from the flow codes](../results/krea2-flow-images.md) left two explanations open. A wrong kind can come from the selector or from the reader. The pictures may also show the trained kind that lies nearest to the code. That second idea arose after the key of the earlier images was opened. It is **post hoc**, and these images cannot confirm it for new codes.

## Images

Same four prompts, image seed 2111, Krea 2 Turbo as before. All images of a category share their noise.

| Set | Images | Rows behind the projector |
|---|---:|---|
| Reader | 8 | The exact code of each earlier exact name (512 values), through the trained reader. Four rows, as in the flow arm |
| Neighbor | 10 | The stored exact state of each distinct trained kind that lies nearest to a flow code **after the reader** |

- The earlier exact-state images are the paired references of the reader set. They were made with the same prompts and noise.
- A neighbor kind can be stored after several prompts. The row that lies nearest to the rebuilt flow states is used, never one that was read after the tested prompt.
- The encoder reads the neighbor names again first. The run stops if a stored state differs by more than 5%.

## Two spaces

The nearest kind before the reader (code) and after it (rebuilt state) is the same for only 5 of the 12 codes. The nearest kind after the reader is therefore not taken as the kind that the flow selected. The neighbor images show the kinds after the reader. Four of the kinds before the reader have no picture: death adder, common European adder, motor grader, moldboard plow. Both spaces are scored, and the second one is descriptive.

## Blind rating

An independent rater, a language model without access to the project, gets opaque images and no arm, code, name, seed or hypothesis.

1. **Kinds.** The 18 new images and the 8 exact references, shuffled. Same fields as in the earlier labels.
2. **Assignment.** For each of the 24 flow pictures, the most similar of the neighbor pictures of the same category (two or three candidates), by the depicted thing and not by scene, light or pose. All candidates have the same image seed, so shared noise favors none of them.
3. **Pairs.** For each reader picture: does it show the same specific kind as each of the two exact references and the generic picture with the same noise?
4. **Relation.** For each flow and neighbor picture: how the depicted thing relates to the prompt (valid kind, related object, component, attachment, occupant, environment, attribute, contradiction, unrelated).

The answers are published before the key is joined.

## Analysis, fixed

**Reader.** Six of the eight exact references show their name and count. *Kept:* the rater calls the reader picture and its own reference the same specific kind (`yes`).

| Kept of 6 | Verdict |
|---|---|
| 5 or 6 | The reader keeps exact kinds |
| 3 or 4 | Undecided |
| 0 to 2 | The reader changes the kind |

A success holds for exact codes. It says nothing about the reader on unclear flow codes, which lie outside the codes that it was trained on.

**Neighbor.** Number of flow pictures that are assigned to the neighbor of their code after the reader. Null distribution: within each category, the neighbors change places between the codes in all orders (324 distinct ones). The two pictures of a code stay together, and a repeated neighbor stays repeated. One-sided.

| p | Verdict | Meaning |
|---|---|---|
| < 0.05 | Supported | The pictures are related to the neighbor. This does not prove retrieval or memory |
| ≥ 0.05 | Not shown | This does not refute the idea: 12 codes, few candidates |

## Limits

Four categories that are no fresh evidence any more. One image for each new state. The kinds of the neighbors are known to the author of the test, who therefore does not rate.
