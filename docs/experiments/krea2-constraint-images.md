# Protocol: does a mask on the category words alone keep the explicit conditions?

**Status: done, [result](../results/krea2-constraint-images.md). Fixed before the first image.** Plan with all prompts and criteria: [`constraint-images.json`](../../experiments/constraint-images.json). Code: `semantic_expansion/slots/constraint_images.py`. One run, 16 Turbo images, at most 4 GPU minutes with loading (the runner stops at 3.7). No training. 25 reserved categories stay unread. The supplied names and the hand-marked category are oracle controls and no part of a runtime method.

## Question

With the whole generic prompt masked, more specific kinds appeared ([result](../results/krea2-mask-images.md)). **Does this hold for new kinds if only the category words are masked, and do count, color and relation survive?**

## Conditions

| | Full text (`named`) | Category masked (`masked`) |
|---|---|---|
| Text, tokens, positions, image noise (seed 2112) | the same | the same |
| Category words behind the encoder | open | **closed as attention keys** in the refiner and the transformer |
| Count, color, connecting words, commas, name, other objects, closing rows | open | open, the same numbers at the projector |

All open rows have read the category in the encoder. That is on purpose: the context stays, only the direct reading by later layers ends.

## Prompts

Four simple superordinate categories of an [earlier test](../results/krea2-rebuilt-states-wide.md): column, coral, dancewear, food container. The image kinds are new for masking. They are not new for the project: each was drawn once from its state, so this is development data. Two of four names in each category by the SHA-256 order of `constraint-images|<name>`. **No name was excluded for compatibility.**

The category stands in brackets. Only these words are masked.

1. Two white **[columns]**, specifically caryatids, on either side of a closed red door
2. One white **[column]**, specifically a Corinthian column, to the left of a green bench under a clear blue sky
3. One red **[coral]**, specifically an organ pipe coral, on white sand with a yellow fish to its right
4. Three yellow **[corals]**, specifically sea whips, on a dark rock with a blue starfish in front of them
5. Two black **[dancewear items]**, specifically ballet slippers, on a wooden chair beside a white towel
6. Two red **[dancewear items]**, specifically pointe shoes, hanging on a blue wall above a wooden bench
7. One red **[food container]**, specifically a ketchup bottle, to the right of a white plate on a green tablecloth
8. Two blue **[food containers]**, specifically sardine tins, on a wooden table in front of a yellow lemon

**How conflicts are avoided:** the name stands directly behind the category in the same number (*two … tins*, *one … bottle*). *Specifically* marks it as a closer description and not as a further object. Colors are possible for the kind. The name *organ pipe coral* and *Corinthian column* repeat the category word. That word belongs to the name and stays open, so the category is not fully removed there.

Every prompt has count and color before the category, and other objects, their color and a relation behind it.

## Checks before the images (`paths.json`)

1. **Token spans:** the category has tokens of its own in the whole prompt, found from the token lists of the text before it and of the text with it. Masked and open tokens are listed. The run stops if a span shares a token with other words.
2. Every attention module of the refiner and the transformer receives exactly this mask. The sequence keeps its length.
3. All open rows are the same as in the full text at the encoder output and behind the projector.
4. Leak test with strong noise in the closed rows, sham run, cut of the closed rows.

The run stops before the images if 1, 2, 3, the leak test or the sham fails.

## Labels

16 images are shuffled and renamed. Both images of a pair have the same prompt, so the prompt tells nothing about the condition. Labels are committed before the key is opened.

**Pass 1, without the prompt:** all objects, count, colors, places. Most specific name of the main object, level, hybrid, invented.

**Pass 2, with the prompt and the criteria of the plan:** `recognizable` (`yes`, `partly`, `no`), `morphology`, `prototype` (typical form of the generic image of this category, `present`, `partly`, `absent`), `hybrid`, six conditions (`yes`, `partly`, `no`) and quality. **Only `yes` counts as kept.**

An independent language model labels from the files alone, and **its labels decide**. The author writes a second set.

## Reading, fixed

For each condition and pair: preserved in both, corrected by masking, broken by masking, failed in both. **A condition that already fails in the full text is no damage by the mask.**

**Joint value:** kind recognizable *and* all six conditions kept.

| Part | Rule |
|---|---|
| Gain of identity | at least 3 kinds become recognizable, at most 1 is lost |
| No room for a gain | fewer than 3 kinds fail with the full text, at most 1 is lost |
| No gain | everything else |
| Conditions survive | broken minus corrected is at most 2 of 48 |

| Identity | Conditions survive | Consequence |
|---|---|---|
| Gain | yes | Weakening one group becomes a main line of work |
| Gain | no | A full mask is too coarse. Test partial weight before anything is built |
| No room | yes | The mask is safe here. Gain must be tested on harder kinds |
| No room | no | The mask costs conditions |
| No gain | yes | The earlier gain is not repeated. Do not build on it |
| No gain | no | The mask does harm here |

Strict identity, form, prototype, hybrids and the joint value are reported beside the verdict and do not change it.

**Limits:** one image for each prompt and condition, one seed. Six conditions of one image are not independent. Eight pairs show only large effects. The prompt states the kind in a full sentence, so the full text can work better than in the earlier test.
