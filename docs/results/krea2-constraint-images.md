# Masking only the category words keeps every explicit condition; most kinds were already right

![Eight prompts: full text and category words masked](../../results/krea2-constraint-images/sheet.jpg)

**Fixed verdict: the mask is safe here, a gain could not show.** With the full text, the intended kind is already recognizable in 6 of 8 images. With only the category words masked it is 7 of 8. **No condition is broken in 48 comparisons**, and two are corrected.

**Joint endpoint (kind recognizable and all six conditions kept): 5 of 8 with the full text, 7 of 8 with the mask.** Two pairs improve and none gets worse. Two pairs are weak evidence: p = 0.5 in a two-sided sign test.

**The second rater sees less room and gives another verdict:** kinds 5 → 6, joint value 4 → 6, "the gain is not repeated, the conditions survive". Both raters agree on the two improved pairs and on the 48 conditions. The first rater decides by the protocol.

[Protocol](../experiments/krea2-constraint-images.md), fixed before the first image. 16 Turbo images at seed 2112, one attempt, 154 s of GPU time with loading and encoding (2.6 of 4 minutes). Labels were published before the key. No training. 25 reserved categories stay unread.

## Is only the category closed?

Yes. All checks ran on the real model before the images.

| Check, eight prompts | Result |
|---|---|
| Closed tokens | Only `columns`, `column`, `coral`, `cor·als`, `dance·wear· items`, `food· container(s)`. No token is shared with another word |
| Attention modules that receive exactly this mask | 2 of 2 in the refiner, 28 of 28 in the transformer |
| Open rows against the full text, encoder output and projector | 0 |
| Open rows against the full text, behind the refiner | 0.009 to 0.023 |
| Leak test (strong noise in the closed rows) and sham run, first velocity | 0 and 0 |
| Closed rows cut out of the sequence, against masking | 0.007 to 0.011 |
| First velocity, masked against full text | 0.09 to 0.73 |

*Corinthian column* and *organ pipe coral* repeat the category word in the name. That word stays open. Their velocity changes least (0.15 and 0.09), so these two pairs hardly test the mask.

## Paired results

First rater. Second rater in brackets where different.

| Endpoint | Preserved in both | Corrected by masking | Broken by masking | Failed in both |
|---|---:|---:|---:|---:|
| Recognizable kind | 6 (5) | 1 | **0** | 1 (2) |
| Count | 7 | 1 | **0** | 0 |
| Color of the object | 8 | 0 | **0** | 0 |
| Color of other objects | 8 | 0 | **0** | 0 |
| Spatial relation | 7 | 1 | **0** | 0 |
| Binding of attributes | 8 | 0 | **0** | 0 |
| Other objects and scene | 8 | 0 | **0** | 0 |
| **Joint endpoint** | 5 (4) | **2** | **0** | 1 (2) |

| Eight images | Full text | Masked |
|---|---:|---:|
| Recognizable kind | 6 (5) | 7 (6) |
| Strict identity: named without help, at least probable, no hybrid | 5 | 6 |
| Correct form | 3 | 5 (4) |
| Typical generic form present / partly | 1 / 2 (1 / 1) | 0 / 0 |
| Hybrid | 4 (1) | 2 (1) |
| All six conditions kept | 7 | 8 |
| Good quality | 7 (8) | 7 (8) |

| Pair | Full text | Category words masked | Change |
|---|---|---|---|
| **sea whip** | Thick knobby branches, named staghorn coral by both raters | Thin whip-like branches, named sea whip by both | **Kind corrected** |
| **pointe shoe** | Right shoes, but also a red garment on the wall and one on the bench | Two shoes, nothing else | **Count and relation corrected**, generic form gone |
| sardine tin | One tin is round | Both have the sardine form | Form better |
| ketchup bottle | Correct | **A second cap at the base** | **Form worse, the only regression** |
| organ pipe coral | Finger-like coral | Tubes with open ends, still no organ pipe coral | Kind fails in both |
| ballet slipper | Square toe of a pointe shoe | The same | Same error in both (second rater: kind fails in both) |
| caryatid, Corinthian column | Correct | Correct | None |

A condition that is already wrong in the full text cannot show damage by the mask. Here only two conditions of one pair were wrong, and both became right. So 46 of 48 comparisons could show damage, and none does.

## What this says about the mechanism

1. **Context and competition remain two different things.** Every open row has read the category in the encoder, and these numbers do not change. Only later layers can no longer read the category rows themselves.
2. **Count, color and relation do not depend on the category rows here**, although the plural ending is closed with them. The number word and the name (*two … tins*) also carry the count.
3. **The two improvements have the pattern of the [earlier test](krea2-mask-images.md):** the typical image of the category goes away (a generic coral, dance clothes) and the kind stays. The two tests together have four kinds gained and none lost. This sum is exploratory: the tests closed different rows and used different sentences.
4. **The full text worked better than before** (6 of 8 against 2 of 8). The sentence *specifically a …*, the kinds and the conditions all changed, so no single cause can be named. One plausible reading: a clear sentence already resolves part of the competition.
5. **Full closing can remove useful information.** The kepi lost its ornament in the earlier test, and here the ketchup bottle got a wrong part. One image each does not show a cause, but both speak for a strength between 0 and 1.

## A strength in place of a mask

For the logits *z* = *q·k* / √*d* and a set *G* of category keys, add log α to *z* **before** the softmax:

`w_j = m_j · exp(z_j) / Σ_l m_l · exp(z_l)`, with `m_j = α` in *G* and 1 elsewhere.

α = 1 is the original model. α → 0 is the mask of this test. The weights still sum to 1, and the open keys keep their ratios.

| Other operation | Why it is different |
|---|---|
| Scale the embedding | The input projection normalizes the length of a row, so the scale is largely lost. The row is still read |
| Set the embedding to zero | The row stays a key that takes attention. It changed the first velocity by 0.24 to 0.73 against the mask |
| Multiply the weights after the softmax without renormalization | The other keys get nothing back. The total output becomes smaller |

**Kept for later, not built:** closing in the refiner only, in the transformer only, and in both.

## What the existing ComfyUI nodes do

Source read, not changed and not run: [ComfyUI-ScaleLockedResidualDiffusion](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/tree/adb912b3c63dbbd8e7adc87e061e2fa1f361a865), `semantic_nodes.py`, `krea2_semantic.py`, `krea2_nag.py`, `docs/krea2-prompt-weighting.md`.

**The strength exists already.** `Krea 2 Semantic Text Encode` finds the exact rows of named phrases. `Krea 2 Token Guidance` adds log *g* to the attention logits of a group before the softmax (`selective_log_odds`, policy `coupled`). The range is 2⁻⁸ to 2⁸. Zero is not allowed.

**It is not the operation that was tested:**

| Reading of the category rows | Mask of this test | Existing node |
|---|---|---|
| Image rows in the transformer | closed | **weakened** |
| Text rows in the transformer | closed | **open** |
| Text rows in the refiner | closed | **open** |

The name rows can therefore still take up the category in 28 blocks and pass it to the image. **Whether weakening for image rows alone gives the same effect is not known.** These images do not validate the node.

| Topic | From the source | Consequence |
|---|---|---|
| Groups | The user names the phrases. Tokens shared with a neighbour are refused | Suitable for a test. Finding the expandable group without the user does not exist |
| Protected concepts | No such type. Phrases without a weight are neutral | They keep their ratios to each other, but gain attention when a group loses it. "Protected" cannot mean "unchanged" |
| Chosen state from a selector | The node checks prompt and tensor against each other and refuses changed conditioning | Inserted states need a new, explicit path. They cannot simply be passed in |
| LoRA | The text encoder's output is unchanged by a weight. A LoRA can change keys, queries and so the share of a group | Compatible by structure. Strength and likeness must be measured with the LoRA. The node's documents list real identity conditioning as not verified |
| Schedules | Windows and schedules by absolute sigma, factors for each block and stage | An early-only weakening can be expressed. It could return ornament late. Untested |
| Scale-Locked generation | Refinement passes start at a low sigma. A window [1, 0.6] does not act in a pass that starts at 0.35 | The category would return at full weight in the refinement. A constant weight or a rule for each stage is needed |
| Acceleration | Weights that change over sigma reset or stop forecasts. Token weights with the INT8 attention are not verified on a GPU | Start with a constant strength and the plain attention |

**No production change follows yet.** First the operation of the node must show the effect.

## Revised research priorities

The condition for a promotion was support for selective attenuation. **Safety has support, the benefit has only weak support in this test.** Conditioning integration moves up as a primary *research* direction because it costs no training, broke nothing here, and limits every selector. It is not a finished capability.

| Rank | Direction | Open question |
|---|---|---|
| 1 | **Conditioning integration** | Which reading of the category does the harm, and which strength keeps ornament? |
| 1 | **Autonomous selection** | No selector turns a generic prompt into one clear kind in new categories ([clean-code result](krea2-clean-code.md)). Masking does not solve this |
| 2 | Finding the expandable group and its strength without a list | Useful only after rank 1 gives a working operation |
| 3 | Better constructor or reader | Not the main loss in the [three-path control](krea2-control-images.md) |

The two first directions need each other: a weakened category without a chosen kind has nothing to replace it, and a chosen kind beside a full category can be mixed with it.

## Smallest decisive next experiment

**Done: [result](krea2-attenuation-images.md).** The proposal was: **does weakening for image rows alone, as the existing node does it, reproduce the effect of the full mask?**

- **Eight prompts where masking changed something:** volumetric flask, lug wrench, juggling ball, bearskin, monkey wrench and kepi (seed 2111), sea whip and pointe shoe (seed 2112). Same text, noise and closed rows as before. Full-text and full-mask images exist.
- **Two new images each:** α = 2⁻⁸, the lowest value of the node, and α = 1/4. The bias acts only where image rows read the category rows. It runs in the test code of this repository, checked against dense attention.
- About 2.6 GPU minutes, limit 4. No training, no download, no new text.

Seven prompts were improved by the mask in kind, foreign parts or conditions. The kepi tests the loss of ornament.

| Outcome at α = 2⁻⁸ | Next |
|---|---|
| At least 5 of 7 improvements return | The node's operation is sufficient. Then test new kinds and seeds, and its use with LoRA |
| 3 or 4 | Undecided. No integration |
| At most 2 | Reading between text rows matters. Then compare refiner only and transformer only |

α = 1/4 shows whether a partial strength keeps the improvement and returns the kepi's ornament.

**These prompts are chosen because the mask acted on them.** The test compares two operations. It cannot measure how often weakening helps. A fresh test must do that later.

## Limits

- One image for each prompt and condition, one seed, eight pairs, two of them nearly without a change of input.
- Few full-text images failed, so the test had little room to show a gain. It is not evidence that the gain is absent.
- No broken condition in 46 possible cases is not proof of safety: six conditions of one image are not independent. Exclusions, several objects of the same category and long prompts were not tested.
- Category and name are supplied by hand. No runtime method is shown.
- Raters are language models. The first one worked in two passes by fresh readers without the key; the project's background, with the earlier masking result, was visible to them. The author's second set is not independent of the hypothesis.

## Reproduce

`python -m semantic_expansion.slots.constraint_images run`, `pack`, `score --rater a` (decides) and `--rater b`. Data: [`results/krea2-constraint-images/`](../../results/krea2-constraint-images/). `paths.json` holds the tensor checks.
