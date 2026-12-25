# One request for 16 different kinds: the encoder knows far more than single answers show

**The fixed goal is reached for the first time against this reference.** A semantic seed that picks any place of the encoder's own list gives **1.97 times** the effective valid visual kinds of the push at layer 11 (goal 1.5), with 4 points more invalid answers (limit 5).

| 89 categories, 16 independent seeds | Effective valid kinds | Against the push | Against single answers | Valid | Goal | Better than single answers, fixed rule |
|---|---:|---:|---:|---:|---|---|
| Push at layer 11 (saved) | 2.31 | 1.00 | | 79% | | |
| Single answers, every token T = 2 (saved) | 2.87 | 1.24 | 1.00 | 80% | no | |
| **List, any of 16 places (main)** | **4.55** | **1.97** | 1.59 | 75% | **yes** | no: 5.3 points more invalid, limit 5 |
| **List, first 8 places** | 3.65 | 1.58 | 1.27 | 81% | **yes** | **yes** |
| List, first 4 places | 2.45 | 1.06 | 0.85 | 86% | no | no |
| Own sampled list for each seed, any place | **5.71** | 2.47 | 1.99 | 74% | yes | no: 6.3 points more invalid |
| **Half of the seeds without the default, no list** | 3.64 | 1.58 | 1.27 | 77% | **yes** | **yes** |

- **The knowledge is there.** 58% of the valid names in the lists begin with a token that the gate of the single request shuts out. The median probability of a valid list name as a single answer is 0.002%.
- **The narrow categories open.** In the 24 categories with at most 1.5 effective kinds, the mean rises from 1.0 to 4.5. 16 of them gain much. *A quarried product* gave *Limestone* 16 times of 16; the list names 15 valid stones.
- **A long list is not necessary.** One request that only excludes the encoder's own default gives as much as the first eight places of a list.
- **Conditions break.** For prompts with a condition, the valid share falls from 71% to 51%. For *a musical instrument played with a bow* the list gives four right names and then harp, flute and piano.
- **One list in five stops after a single name.** That is a failure of the request, not of the knowledge.

[Protocol](../experiments/krea2-enumeration.md), fixed before the run. Encoder only, 93 s of 120 s, all 129 prompts and all controls complete, 24.7 GB at most in tensors. No images, no training. The list is a diagnostic and a reference here, not a decision about the final design.

**Main limits.** Names judged by a language model, not images: whether Krea 2 draws the new kinds is open. The categories were used in earlier tests, though not with lists. The threshold of 5 points is missed by the main policy against single answers by 0.3 points, inside the uncertainty [+0.4, +10.1].

## 1. What a list holds

| | Categories (89) | With a condition (20) | Fixed (20) |
|---|---:|---:|---:|
| Names written | 13.1 | 13.0 | 12.8 |
| Different texts | 13.0 | 12.7 | 12.8 |
| Different valid identities | 8.8 | 6.0 | 2.9 |
| **Different valid visual kinds** | **7.3** | 5.2 | 1.8 |
| Visual kinds in 48 single answers | 4.9 | 3.6 | 1.4 |
| Of them also in the list | 2.4 | 1.8 | 1.1 |

- **Raw names are not kinds.** Of 13 names, 9 are valid identities and 7 look different.
- **List and single answers complement each other.** Only half of the kinds from 48 single answers are in the list. Together they hold 9.7 kinds.
- **Independent lists still add kinds:** 7.6, 10.2, 12.4 and 13.8 after one to four sampled lists (30 categories, all names labeled). So 16 names are no upper bound of the knowledge.
- This agrees with the [earlier knowledge test](krea2-encoder-knowledge.md): the encoder accepts 92% of the listed names, but chooses 2 to 3.

**Categories with much more** (1.5 times and at least one effective kind more than single answers): 47 of 89 for any place, 41 for the first eight, 56 for own lists, 26 of 88 for the half without default (one category has no default to exclude).

**Of the 24 narrow categories**, 15 have at least six valid kinds in the list, nine have five or fewer. Five of these nine lists stopped after one name. *A bee colony member* and *a type of cave* have three; for a bee colony that is the complete set.

## 2. Choosing is a separate step

| Kinds after 1 / 2 / 4 / 8 / 16 seeds | |
|---|---|
| Single answers, T = 2 | 0.8 / 1.2 / 1.9 / 2.6 / 3.5 |
| List, any place, independent seeds | 0.7 / 1.3 / 2.2 / 3.5 / 5.1 |
| List, first 8 places, independent seeds | 0.8 / 1.4 / 2.2 / 3.2 / 4.1 |
| Own list for each seed, any place | 0.7 / 1.4 / 2.4 / 4.1 / 6.5 |
| Half without default | 0.8 / 1.3 / 2.1 / 3.1 / 4.3 |
| *List, each place once* | *0.8 / 1.3 / 2.3 / 4.2 / 7.3* |

- **Each place once** reaches 6.8 effective kinds. This is the same knowledge as in the main policy, only spent without repetition. It suits deliberate exploration of a series. Independent seeds suit normal use.
- **For one or two images the methods hardly differ.** The gain shows from about four seeds.

## 3. Along the list

| Place | 1 | 2 | 3 to 4 | 5 to 8 | 9 to 16 |
|---|---:|---:|---:|---:|---:|
| Valid | 91% | 88% | 83% | 76% | 65% |
| Too general | 1% | 1% | 3% | 2% | 5% |
| Breaks a condition | 2% | 3% | 4% | 4% | 5% |
| No member (drift) | 1% | 3% | 6% | 11% | 14% |
| Unreal | 4% | 6% | 5% | 8% | 11% |
| Synonym of an earlier name | 0% | 0% | 3% | 4% | 7% |
| Looks like an earlier kind | 0% | 10% | 9% | 13% | 15% |
| **New valid visual kind** | 91% | 78% | 71% | 59% | 41% |
| New, and never in 48 single answers | 7% | 24% | 47% | 46% | 36% |
| Probability of the strongest first token | 66% | 68% | 56% | 47% | 40% |
| Its first token was open in the single request | 94% | 65% | 41% | 34% | 30% |

- **Kinds after 1, 2, 4, 8, 16 places: 0.9, 1.5, 2.7, 4.6, 7.3.** The second half gives 37% of all kinds, at 65% validity. **Eight places are the better compromise.**
- The first name equals the default in 57% of the categories, so the list starts where the single request ends.
- Exact repetitions are rare (3% in the second half). Drift to related things is the main error, then invention: *Baguette de Lyon, Baguette de Nice ...*
- 21% of the valid names have more than four tokens, 0.5% more than eight.

## 4. Instruction or memory?

| 2 by 2, effective kinds | Without earlier names | With earlier names |
|---|---:|---:|
| Asks for **one** kind | 2.87 | 3.11 (its default excluded) |
| Asks for **16 different** kinds | 3.21 (first name only) | 4.55 one list, 5.71 own lists |

- **Neither part alone is enough.** Instruction alone: +0.34 [−0.02, +0.72]. Excluded default alone: +0.25 [−0.17, +0.67]. **Both together: +1.68 [+1.01, +2.34].**
- The table is not strictly additive. The controls draw at T = 2, the lists at T = 1 or with the strongest token, and one excluded name is less memory than up to 15.
- **The cheap mixture needs no list.** Eight seeds from the normal request and eight with the default excluded: +0.77 [+0.51, +1.05], 58 categories better, 19 worse. The difference to the first eight places is −0.05 [−0.56, +0.49]. In the narrow categories it does less: 2.0 against 3.6.
- **So the useful part is: keep the default as one possibility and take its weight away in the other cases.** That is a change of a preference and not a list. More steps of exclusion would come closer to the list.

## 5. Conditions and fixed prompts

| | Condition: effective kinds | Valid | Breaks it | Fixed: valid |
|---|---:|---:|---:|---:|
| Single answers | 2.43 | 71% | 20% | 73% |
| List, any place | 3.28 | 51% | 33% | 61% |
| List, first 8 places | 2.59 | 54% | 34% | 66% |
| Half without default | 2.68 | 67% | 21% | **58%** |
| List, any place, checked | 3.41 | 73% | 21% | 78% |

- **With a condition, the gain is not shown** (list +0.85 [−0.38, +2.04]), and validity falls. A request for 16 kinds goes on when no right ones are left. A fixed number is wrong for *musical instruments with a bow*.
- **Excluding the default is wrong for a fixed prompt**, because the default is the thing itself. No such policy may run on it.
- **A list does not show whether a prompt is open.** Lists stop after one name in 20% of the fixed and 19% of the other prompts.
- *Exploratory:* in fixed prompts 85% of the names repeat a word of the prompt (*Red Panda in Misty Valley*), otherwise 28%. Separation 0.85, better than all signals before. It was found afterwards and is only a comparison of texts.
- **The check of the encoder helps more here than with single answers** (secondary): on the categories 4.30 effective kinds at 85% valid, 1.50 times single answers with 5 points fewer invalid ones. It still rejects 21% of the valid names and accepts 45% of those that break a condition.

## 6. Cost

| One prompt alone, no optimization | |
|---|---:|
| Reading the request (71 tokens) | 0.03 s |
| Each further token | 0.029 s |
| One ordinary answer | 0.09 to 0.20 s |
| List: 1st / 4th / 8th / 16th name | 0.09 to 0.21 / 0.4 to 1.1 / 0.7 to 2.5 / 1.7 to 3.5 s |
| Tokens in a list | 61 on average, 58 to 144 in the complete ones of this measurement |
| Cache of keys and values | 11 MB after the request, 19 to 32 MB at the end |
| Another seed from the same list | 0.004 ms, plus the normal conditioning pass |

- Six prompts, times per step synchronized. In a batch, 129 lists took 5.2 s and 516 sampled lists 6.8 to 8.4 s.
- Excluding the default needs two ordinary answers, about 0.25 s (calculated, not measured together).
- **One of six lists changed between batch and single run.** Chosen tokens must be stored, as before.

## 7. Which limits are left

| Limit | State |
|---|---|
| **Knowledge** | Not the limit in most categories |
| **Shape of the single answer** | Confirmed as the main cause: the same encoder names the other kinds as soon as the default is no longer allowed |
| Request | 19% of the lists stop after one name. There the single answers are better (3.3 against 0.8 kinds). In the 72 complete lists any place gives 5.4 against 2.8 |
| Length | Eight names are enough for most of the gain |
| Validity | Falls with each place. Conditions suffer most |
| Drawing | **Not tested for these kinds** |

## 8. What follows for the mechanism

**Later finding:** the instruction and the excluded default were compared here with unequal procedures. A [comparison with equal ones](krea2-preference-shift.md) finds that their effects add up and does not confirm that they work only together.

1. **The target of a learned part is now concrete:** lower the preference for the encoder's own default, and for what was already named, inside the prompt's conditions. It does not need to produce identities.
2. **Possible routes, by evidence.** (a) Exclusion of the default: tested, cheap, no list. (b) Two or three steps of exclusion: a short version of the list, untested. (c) The same effect without written names, by a change of the internal state between *with* and *without* exclusion: untested, closest to the goal of an adapter. (d) Lists as training data for such an adapter: possible, but only from training categories and only after filtering, because a third of the late names is wrong.
3. **Open or fixed: let the user mark it.** The user marks the phrase that may vary, as with the present semantic groups. The request gets the marked phrase and its context. Unmarked tokens keep their conditioning. No kinds are supplied, and no unreliable detection is needed. Conditions inside the marked phrase still need protection. Automatic detection stays a separate task.
4. **Stable reuse:** store the chosen tokens for prompt, marked phrase, semantic seed and policy, and use them in all passes and stages. The diffusion seed stays independent.
5. Two modes are useful: independent seeds, and a series without repetition.

## 9. One recommendation

**Done, see [images of the listed kinds](krea2-enumeration-images.md). A small image test, at most 30 Turbo images and 5 GPU minutes: does Krea 2 draw the kinds that single answers never reach?** The [image test before](krea2-recurrence-images.md) used mostly easy defaults. The new names are rarer, and the encoder's knowledge says nothing about the drawing. If they do not appear in images, neither a list nor an adapter trained on it helps.

| 5 of the 24 narrow categories: the first ones in the random order of the run, whatever their lists hold | Images |
|---|---:|
| Generic prompt | 5 |
| Single answers, two seeds | 10 |
| First 8 places of the list, three seeds | 15 |

Equal diffusion seeds, invalid choices kept, rows of up to eight tokens, blind judgment of kind and quality. If most of the valid new kinds appear, the next step is the internal version of the exclusion (route c). If not, the choice must stay with kinds that Krea 2 can draw.

## Labels

Four independent raters shared 4,347 new answers by prompt, in random order without arm, place or probability; labels of the earlier test for the same prompts were shown as fixed names. All labels were published before scoring. A fifth rater repeated 30 prompts (825 answers): same letter 95%, same on valid or not 97%, same on look-alikes 99%. In the 24 shared categories both label sets give the same order: any place, half without default, first eight places, single answers.

## Repeat

`python -m semantic_expansion.slots.enumeration measure`, `ask`, `judge`, then `limits.py`. Files: [`results/krea2-enumeration/`](../../results/krea2-enumeration/) with all lists, controls, probabilities, labels of all raters and values for each category.
