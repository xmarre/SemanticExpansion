# Protocol: one request for several different kinds

**Status: done, see the [result](../results/krea2-enumeration.md). Fixed before the run.** Code: `semantic_expansion/slots/enumeration.py`. Plan: `experiments/enumeration.json`. One run with the encoder only, at most 120 GPU seconds with loading (the runner stops at 110). No images, no training, no downloads. The 25 reserved categories are not read.

**Question.** [Independent draws](../results/krea2-every-token.md) of the frozen encoder repeat one sure answer in a quarter of the categories. Does it reach more valid kinds when one request asks for 16 *different* ones? If yes, does the instruction do it, or the sight of its own earlier names?

A list inside the encoder is a **diagnostic and a reference** here. It is no decision about the final design.

## Arms

| Arm | Request | Sees earlier names |
|---|---|---|
| `every token, T 2` (reference, saved answers) | one kind | no |
| **Strongest list** | 16 different kinds, strongest token at each step | yes |
| **Own sampled list for each seed** | the same, T = 1 | yes |
| `list request, first name only` | 16 different kinds, T = 2, ends after the first name | **no: instruction alone** |
| `single request, default excluded` | *It is not \<default\>. Which specific kind is it?*, T = 2 | **the default alone** |

- Everywhere the gate of the test before: only tokens with at least 1% of the probability of the strongest one.
- The two controls and the reference make a two by two table: instruction, memory, both, neither. The excluded default is the encoder's own strongest answer. A name for it is never supplied.
- **Wording of the list request:** two candidates. The 24 development categories decide by the number of different lines alone. Nothing reads their content.

## Choosing from a list is a separate step

| Policy | Meaning |
|---|---|
| **Any place, with replacement (main)** | 16 independent seeds, each picks one place of the strongest list. Expected values from 100 sets of 16 |
| First 4 or 8 places, with replacement | Is a short list enough? |
| Each place once | Deliberate exploration without repetition. **It shows no better knowledge**, it only spends the list evenly |
| Own list, any place or first place | Each seed writes its own list |
| Any place, checked | With the encoder's yes or no question of the test before and its frozen threshold. Secondary |
| Half default excluded, half plain | Seeds 1 to 8 with, 9 to 16 without. A cheap policy that keeps the default |

Repeated texts are removed from a list before a place is picked. This needs no knowledge of kinds.

## Data

The prompts of the test before: 89 categories, 20 fixed prompts, 20 open prompts with a condition, each reported apart. The categories are unused for lists, but not fresh.

**Order:** wording, all strongest lists, four sampled lists for every prompt, one prompt alone for latency, the two controls, probability of each listed name under the ordinary request, the check, then more sampled lists up to 16. Each step runs only if it fits. All steps cover all prompts, so no part is favored if time ends.

## Labels

Scheme, guide and rating as before: V, G, C, W, U with identity, visual kind and rarity. Known labels of the same prompts stay and are shown, so that equal things keep equal names. The rater sees no arm, no place and no probability. A second rater repeats a sample. Names chosen by any policy and all names of the strongest lists are labeled, and for 30 categories four complete sampled lists.

## Values

- **Main: effective number of valid visual kinds in 16 seeds**, with the share of valid answers.
- The list itself: names written, different texts, valid identities, visual kinds after joining, and how many of the kinds from 48 single answers it holds.
- **Along the list:** kinds after 1, 2, 4, 8 and 16 places. For each place: repeated text, synonym, look-alike, too general, broken condition, no member, unreal, rare, tokens, probability. Kinds that never came in 48 single answers, and whether their first token was inside the gate of the ordinary request.
- First name of the list against the default.
- Independent lists: kinds in one to four lists together.
- **Cost of one prompt alone:** request pass, time to the 1st, 4th, 8th and 16th name, tokens, cache size, another seed from the same list, and one ordinary answer. Batched times apart.

## Rules

1. **A policy reaches the goal** if its main value is at least 1.5 times that of the push at layer 11 and at most 5 points more answers are invalid.
2. **It beats every-token sampling** if the main value is higher (interval above 0) with at most 5 points more invalid answers.
3. **A category has much more** if its main value is at least 1.5 times that of the reference and at least 1.0 higher. Counted for all, and for those with at most 1.5 effective kinds before.
4. All policies are reported.

## Reading

| Outcome | Next |
|---|---|
| Goal reached | The knowledge is there and the single request hides it. Look for the shortest mechanism with the same effect |
| Many kinds, more invalid | Knowledge is there, validity limits it. Compare short lists |
| Instruction alone is enough | No list needed: one answer under another request |
| Exclusion alone is enough | A push away from the default is the target of an internal mechanism |
| Only both together | Memory of earlier choices matters |
| No more kinds | Request, length, validity and knowledge are examined apart. It does not prove that the encoder knows few kinds |
