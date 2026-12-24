# Does the image side offer other plants when it stops reading the category?

Status: exploratory diagnostic, not run. No image exists and the runner is not written.

**Main problem of interpretation:** the test removes the text that establishes botanical identity. A failure is therefore hard to read, because the model may simply lack the text that it needs to finish any plant. Loss of the default plant would not show access to other kinds. A test that keeps `tropical plants` in the text is preferred ([design](krea2-latent-kinds.md)).

## Where a choice without a name could still come from

Named states bring out a plant, but the name makes the choice. The table covers sources of a choice without one, for Turbo and `tropical plants`. Results without a link are in [PR 3](https://github.com/xmarre/SemanticExpansion/pull/3).

| Source | Evidence so far | Open? |
|---|---|---|
| Composition of the first steps | Varied scenes give 0 new plants in 16 images, and the later generic text brings the default plant into 14 of 16 ([result](../results/krea2-early-composition.md)) | This strategy is not pursued. Other interventions in these steps stay open |
| Words for a setting | 3 missing plants once each in 32 images, default plant in 31 ([result](../results/krea2-scene-settings.md)) | Weak |
| Differences between seeds in the text rows | Enlarged: 2 of 32 against 4 of 32 for a random push, in steps 0 to 1 only. In later steps the differences overlap with an unrelated object as much as with plant names | Weak |
| A Gaussian or linear space of plant names | 0 of 16, blends and unreal plants. The source is derived from names | This construction failed |
| Removing the default plant by constructed states | 18 images without it, no new listed plant | Not enough by itself |
| The image rows, with weaker or missing category text | None | Yes |
| The text encoder's own language model | The complete language model is in the encoder file. It could draw a kind by itself | Yes, see below |

One pattern connects the results. **The generic text is one fixed state for all seeds, and in steps 2 to 7 that state is enough to bring the default plant.** This does not show where a kind is selected. A choice may need either less of that state, so that the image side decides, or a different state for each image.

## Candidates

| No. | Test | Cost | What a failure rules out | Expected information |
|---|---|---|---|---|
| 1 | **Late reading:** generic text in steps 0 to 1, no category text in steps 2 to 7 | 32 images, about 8 minutes | Little by itself, because the category is missing too | Moderate. Only a success is easy to read |
| 2 | **Encoder's own draw:** the language model of the text encoder continues the generic prompt, and its sampled states go in as added rows | A text-only measurement first, a few minutes and no images | The encoder as a source of varied kinds | Useful as a reference, but the outcome is fairly predictable, because added name states already work. The kind becomes an explicit name inside the encoder, so this is close to prompt expansion and not clearly within the goal of the project |
| 3 | Enlarge seed differences after block 7 in steps 2 to 7 | 64 images | One place and strength | Low. The differences show no preference for plants |
| 4 | Raw as source of the composition | 16 or more images, 87 GiB for both models | One hand-over point | Low after the composition result |

No run has removed the generic text from the later steps. The stored states hold text rows only, for seeds without images.

## Design of the test

Steps 0 to 1 read the unchanged generic text, so the image starts as `tropical plants`. Steps 2 to 7 differ. Seeds 16 to 31.

| Arm | Steps 2 to 7 | Question |
|---|---|---|
| `none` | The prompt template with an empty prompt. The words `tropical plants` are gone, also from the suffix rows | What does the image side make of this start by itself? |
| `random` | Generic states plus a random direction. For each token and layer tap, it has the length of the state itself for the category rows, and of the change in `none` for the suffix rows | Is a large disturbance enough, with the category still present? |

2 arms × 16 seeds = **32 images**, about 5 minutes at 8.5 s each and 3 minutes for loading. Unchanged images for these seeds exist. The plan is `experiments/late-reading.json`.

- **No plant name and no statistic of plant names is used anywhere.** Listed plants enter only when images are scored.
- Named text in the same steps brings the named plant into the plain scene in 7 of 8 images. The start of the image therefore leaves room for other plants.
- Checks as before: the written state arrives, steps 0 to 1 read the generic state, and the latents at the start of step 2 are identical to the unchanged run. The distance of the final latents to the unchanged run is recorded.
- The blind set holds 48 images: 32 new ones and 16 unchanged ones. Scores and the full report are those of the [composition test](krea2-early-composition.md#always-reported-whatever-the-verdict).

## Rules, fixed before generation

`New`, `usual` and the thresholds are those of the composition test. Fan palm joins the `seen` kinds. Only images that keep the category fully count, and the count that also includes images that keep it in part is reported beside it.

| Verdict | Condition, of 16 images |
|---|---|
| Fails (threshold not reached) | At most 1 image with a new listed plant |
| Mode replacement | At least 5, and one kind is in more than half of them |
| Works | At least 5 with a new kind that is not in `seen`, at least 3 such kinds, and none in more than half. `none` must also beat `random` (one-sided exact McNemar test, p < 0.05), otherwise `unspecific` |
| Undecided | Everything else |

An arm is not usable if 8 or more images are hybrid or malformed, or if 8 or more do not keep the category even in part. The control is weak or too strong by the limits of the composition test, applied to the final latents. A gain over it then stays undecided. The same holds if `random` is not usable.

| `none` shows | Reading | Next step |
|---|---|---|
| Works | Reading the category in the later steps holds the default in place, and the image side has other kinds to offer | Find the smallest reduction of that reading: which tokens, blocks and steps. This would be a mechanism without training and without names |
| No new kind, the default plant is gone in at least 8 images, and at least 8 images keep the category and show a plant that is confirmed to a genus | The text brings the default, and the image side offers no other listed kind in this setup | The choice has to come from text states that carry an identity and differ between images. Candidate 2 or a learned source then become the question |
| No new kind, and the default plant stays in at least 9 images | The first two steps also fix the default. With the composition result, each window is enough by itself | A mechanism that acts in one window only cannot remove the default |
| No new kind, the default plant is gone in at least 8 images, and fewer than 8 images show such a plant | Inconclusive. The model may need text to finish any kind of plant | Do not count this as evidence against the image side |
| Unspecific or undecided | No claim | Report all counts. No more seeds without a specific causal question |

**Expectation, stated before the run:** probably no gain. The default plant or unidentified foliage is more likely.

## Limits

- 0 of 16 allows a true rate of up to 17%.
- `none` removes the category and changes the suffix rows together. Only a success would justify separating them.
- `random` keeps the category: its category rows still have a cosine of about 0.7 to the original state, at about 1.4 times its length. It also keeps all rows open, and `none` closes three. A gain of `none` over `random` therefore does not separate the missing category from the smaller number of rows. A control with random rows in place of the category would, and is only worth its cost after a success.
- An empty prompt is unusual for Turbo without guidance. A decline in quality would limit the reading.
- A failure would not show that the image rows hold no information about other kinds. It holds for this start, these steps, Turbo and one category.
