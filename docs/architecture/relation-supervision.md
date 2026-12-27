# Does the training objective separate a subordinate kind from an associated concept?

**Short answer: the objective has no term for this, but association is the smaller fault. Most wrong answers are kinds of a *neighboring* training category, not parts, tools or occupants.** An association appears when the training text knows a topic only in another relation. The useful next data are therefore pairs of categories with one topic and different relations. Hard negatives alone have little support in the present evidence.

No model was run and nothing was trained. The analysis uses committed answers, the training text and stored encoder scores. **It is post hoc:** the question arose from pictures of four categories. Evidence classes: **Project** (measured here), **Derived** (follows from code or text), **Literature**, **Hypothesis**.

## How often is a wrong answer an association?

541 pairs of a category and a kind were read without the arm: 100 unseen categories (50 near, 50 far), one draw of the flow for each. The "kind" is the nearest stored kind that was not read after the tested prompt. It is **not** what an image would show.

**Later finding:** this judgment is unfair to answers outside the training kinds. With [neutral references](../results/krea2-neutral-references.md), the nearest kind of the linear map is valid in 85% instead of 40% of another 60 categories. The present flow stays at 26%.

| Relation of the nearest kind, of 100 | Flow, before the reader | Flow, after the reader | Linear map, before | Linear map, after | Copy of a near training list | Flow, other prompt |
|---|---:|---:|---:|---:|---:|---:|
| **Valid subordinate kind** | 24 | 21 | **51** | 34 | 18 | 0 |
| Sibling or similar object of another category | **45** | **45** | 34 | 47 | 54 | 6 |
| Contradiction of an explicit word | 8 | 9 | 8 | 10 | 6 | 0 |
| Component | 2 | 2 | 1 | 2 | 4 | 2 |
| Accessory, tool, thing that goes with it | 4 | 3 | 2 | 2 | 3 | 1 |
| Occupant or user | 5 | 5 | 2 | 3 | 5 | 2 |
| Typical environment | 0 | 0 | 0 | 0 | 4 | 0 |
| Attribute, material, technique | 4 | 1 | 1 | 1 | 0 | 0 |
| Unrelated | 8 | 14 | 1 | 1 | 6 | 89 |

1. **The association hypothesis holds for a part of the errors only.** Of 68 related but wrong flow answers before the reader, 15 are associations (22%), 45 are siblings and 8 contradict a word.
2. **The flow has the same profile as a copy of a near training list.** Valid answers differ by +0.06 [−0.03, 0.14]. It moves by topic to the nearest list that training held.
3. **The linear map finds a valid kind twice as often**, +0.27 [0.17, 0.37], and gives fewer associations, −0.09 [−0.16, −0.02]. It has no negatives, no seed and no choice. The comparison favors it a little, because a mean lies closer to typical kinds than a single draw does.
4. **The reader does not create associations.** Before and after it, their number is 15 and 11. But the *identity* changes: only 44% (near), 47% (far) and 57% (trained categories) of all flow answers keep their nearest kind. The change that was seen for 5 of 12 image codes is general.
5. **The lists understate validity.** 18 of the 24 valid flow answers are not listed for their category.

**Limits.** One reader, a language model, that knew the hypothesis. It accepted 33 of 38 listed kinds that were hidden among the pairs, so it is somewhat strict. Some borders are a matter of judgment, mostly between sibling and accessory. Intervals cover the choice of categories only.

## Where the associations come from

**The four pictured categories are explained by what training holds (Derived):**

| Prompt | Training categories on this topic | Nearest kinds of the flow |
|---|---|---|
| a bee dwelling | only *a bee species* | bees |
| a harmless snake | *a venomous snake*, *an elapid snake*, *a constrictor snake*. No harmless group | kraits, mambas, adders |
| a tractor or field vehicle | *a farm machine*, *an old farm tool*. No tractor group | hay rake, seed drill, plow |
| a puppet | *a doll*, *a stuffed or soft toy* | dolls |

- All four unseen categories about bees gave a bee: dwelling, honey, bee product and beekeeping item. In the same way, *a coral species* gave a coral reef fish.
- **Hypothesis:** training never asked the selector to read the relation. If a topic occurs in one relation only, the topic alone is a sufficient cue. "Bee" then leads to a bee, whatever the prompt says about it. The data allow this shortcut. No loss on the same data forbids it.

## What the present objectives reward

| Objective | A right kind | A valid kind that the list lacks | A sibling or associated kind |
|---|---|---|---|
| Flow | Target | No term | **No term.** It is only absent |
| Combined levels | Target | Loses probability | Loses probability only where its code entries differ |
| Trained score (softmax over about 10,000 kinds) | Target | **Counted as wrong** | Counted as wrong. The gradient grows with its present score, so close wrong kinds already weigh most |
| Linear map | Mean of the targets | No term | No term |

**This is the strongest evidence against hard negatives as a cure:** the score already had every sibling and every associated training kind as a negative, and the hardest ones weighed most. In all four groups of new categories it was not better than the linear map without negatives ([rank test](../results/krea2-selector-choice.md)). The test does not isolate negatives, because the network is also larger and was best after 200 steps.

**The fault lies outside the training categories.** There, 91% of the flow's nearest kinds are listed (46% when rows of the own prompt do not count). Negatives *for training categories* mainly sharpen what is already known. They help new categories only if they teach something general, such as the relation.

## Hard negatives or more unrelated categories?

| Supervision | Fault it addresses | Evidence | Assessment |
|---|---|---|---|
| **One topic in several relations**, each with its own kinds: bee species, bee dwelling, bee product, beekeeping item | Shortcut by topic. Associations and part of the siblings | Pattern above. Not tested | **First choice.** Mainly new *positives*. Each group gives the hard negatives of the others at no cost |
| **Narrower request against members that do not fit it** | Contradictions (8 to 9%) | Exists in the text | Second. Cheap, but the lists are no complete answer |
| **Sibling categories as negatives** | Siblings (45%) | The score had them without gain | Only as an addition |
| More unrelated categories | Gaps in topics | Doubling the categories gave +4.5 (near) and +8.9 points (far) at equal steps in an earlier selector ([result](../results/krea2-learned-feedback-training.md)) | Works a little. Each new topic also adds its nearest-list error |
| Associated kinds as negatives, without a new positive | Associations | None | **Last.** It says "no bee" and not what a bee dwelling is |

**Relational data are more useful than the same number of unrelated categories: plausible, not shown.** The comparison needs equal amounts of text.

*Literature:*
- Classifiers for "x is a kind of y" mostly learned that y is a typical category word. They accepted mismatched pairs almost as often as true ones ([Levy et al., 2015](https://aclanthology.org/N15-1098/)). Wrong pairs must therefore reuse the same category words and the same kinds in both roles. Otherwise a network learns the words and not the relation.
- Harder negatives do not always transfer better, and hidden right answers among them do more harm the harder they are ([Robinson et al., 2021](https://arxiv.org/abs/2010.04592)).

## Do the present data support it?

| Material | Amount | Quality | Use |
|---|---:|---|---|
| Kinds of a category that a narrower request does not hold | 36,358 pairs, 4,325 requests | In 60 read pairs, 3 to 6 fit the request after all ("an australian plant that grows as a tree": *blue gum*), about 8 more are unclear | Contradiction, after a check |
| Kinds of the same domain that a category does not list | 191,303 pairs | 0 of 60 read pairs were right answers. Most are easy ("a knot": *jet engine*) | Siblings, if chosen by closeness |
| Topic in two relations, such as *a bicycle* and *a bicycle part*, *a dog breed* and *a dog accessory*, *a cake* and *a cake decoration* | **About 20 topics** among 1,024 categories (search by shared words, then read) | Right by construction | Too few to train a general relation. Enough for a first test |
| Pairs of this reading | 541 pairs, 100 unseen categories | One reader | **Test only.** Never training: these categories are the held-out ones |
| Encoder's member score | 40,953 pairs, mostly unseen categories | Weak where it matters, see below | No automatic label |

**The frozen encoder cannot label hard negatives by itself.** Its member score puts a valid kind above a related wrong one in 76% over all categories, but only in 24 of 38 pairs *inside one category*. It accepts 34 of 63 siblings and 6 of 7 occupants. Scores exist only for pairs that earlier selectors gave, so this sample is not random.

**Stored states:** they hold every training name after its own category prompts, and the expectation after all categories and narrower requests. This is enough for negatives of the first two rows and for the 20 topics, without a new encoder pass. New relational categories need new text and new states.

## Valid alternatives must stay valid

A generic prompt has many right answers, and no list is complete. Rules for any use of negatives:

1. **Not listed is not wrong.** Only pairs that were read as wrong, or groups that exclude each other by definition, may be negatives.
2. All right kinds of a prompt stand together in the numerator. Siblings *inside* the category are never negatives of each other.
3. Names in several categories (1,771 of 11,839) are left out as negatives, unless the pair was read.
4. A negative acts on a *score* of prompt and kind. The choice between valid kinds keeps its likelihood or flow, so that pushing away wrong kinds does not favor one right kind.
5. Report the number of distinct valid kinds beside validity. A gain in validity with fewer kinds is a loss for this project.

## What to do next

**The test below ran in a changed form: [result](../results/krea2-relation-test.md).**

**No new architecture and no training before the control images are read.** If they show that the reader fails, this page changes nothing at that point.

**Smallest test without training, minutes on the CPU, stored states only.** It asks whether the expectation holds the relation at all:

1. Take the 100 read categories. For each, compare valid kinds with wrong related kinds by the closed-form linear map: how often does the valid kind score higher *inside the same category*? Separate values for siblings, contradictions and associations.
2. Repeat with a map whose target is moved away from the kinds of the nearest training lists. Strength chosen on dev categories. This is contrast in closed form.
3. Control: the expectation of another category.

| Result | Meaning |
|---|---|
| Associations are ranked lower than valid kinds, siblings are not | The relation is in the expectation. The flow lost it. Return to the choice and its training |
| Contrast improves unseen categories | Contrast transfers. Hard negatives from the present text are worth a training |
| Contrast improves dev only, or nothing | Negatives from this text do not transfer. New relational positives come first |
| Valid kinds are not above associations at all | The place after "specifically a" does not hold the relation. Change the place or the wording first |

*Limits:* the 541 pairs were partly chosen by the linear map itself, which gave 200 of the 638 answers. Leave out its own answers for a fair rate, or read fresh pairs. Associated pairs are few, so only large differences count.

**If data are written later:** about 100 topics with three to four relations each, split by *topic*, so that no topic of the test occurs in training. Compare with the same amount of unrelated categories. This is the test that decides the question of this page. It needs its own approval and review.

## Which bottleneck does this support?

| Candidate | Evidence here |
|---|---|
| Generalization beyond the training lists | **Best supported.** The flow behaves like a copy of a near list, for siblings and associations alike |
| Association in place of subordination | Real, about a fifth of the related errors. A consequence of the first |
| The flow as a form of choice | Loses about half of the valid places that a linear map finds |
| Reader | Changes the nearest kind in about half of the cases, but not the share of associations. Its effect on pictures is for the control images to show |

## Reproduce

`python -m semantic_expansion.slots.relations draw` and `score`. Data: [`results/krea2-relation-reading/`](../../results/krea2-relation-reading/): `blind.txt` (pairs as shown), `letters.txt` (reading, one letter for each kind), `key.json` (arms), `score.json`.
