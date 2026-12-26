# Replacement training text: the data set and its checks

**An independent review and a small amendment followed: [adjudication](krea2-replacement-text-review.md).**

The [first training text](krea2-learned-feedback.md), written by the frozen encoder, did not pass. This text replaces it. A language model wrote it by [fixed rules](../experiments/krea2-replacement-text.md). It is supervision from outside the encoder.

**All eight fixed limits are met in a reading by the writer itself and in an independent one.** Both readers are language models. This page describes the frozen text before any training.

## Data set

| | Training | Development | Near | Far | All |
|---|---|---|---|---|---|
| Categories | 1,024 | 41 | 70 | 87 | 1,222 |
| Different names | 11,803 | 562 | 919 | 1,153 | 14,006 |

- Training may draw 10,074 of its names. 1,729 are withheld as unseen names of seen categories.
- 4,328 narrower requests for training. Each has at least two answers that may train, 3.4 on average.
- Three wordings of each category and the requests give 7,400 contexts.
- Aim: 1,350 to 1,500 categories *before* the filters. Reached: about 1,330 written, 1,299 after the rules, 1,222 after the split and its overlap rules. The limit of 1,000 for training holds with a margin of 24.

Files: `training/replacement/frozen/entries.json` is exactly what the training reads. `training/replacement/built/` holds the complete inventories with the evidence of each name, and all rejected entries with their reasons. `training/replacement/*.txt` are the sources. `frozen/manifest.json` holds the hash of every file.

## Fixed limits

| Criterion | Found | Needs |
|---|---|---|
| Name belongs to the category | 100% (98 to 100) | At least 80% |
| Name fits the request | 98.7% (96 to 99.8) | At least 75% |
| Request is a real restriction | 98.0% (95 to 99.5) | At least 80% |
| Request gives its answer away | 0% (0 to 2.0) | At most 5% |
| Name is an established kind | 99.3% (97 to 100) | At least 90% |
| Kind can be seen in a picture | 98.0% (95 to 99.5) | At least 85% |
| Answers that repeat another answer | 0.9% | At most 20% |
| Wrong names in 60 lists | 1.0% (8 of 795) | At most 20% |
| Categories: training, near, far | 1,024, 70, 87 | 1,000, 48, 48 |
| Training categories with three requests or more | 88.9% | At least 80% |
| `written` names without support on the web | 3 of 100 | At most 10 |
| Membership check on its independent half | 98.3% kept, 9.2% wrong accepted | At least 80%, at most 20% |

150 relations and 60 lists, 95% intervals. The writer read its own text, so faults that it cannot see are missing here. While it read, it found wrong merges of names ("washer" became "washing machine") that all earlier automatic checks had passed. These are corrected in the whole text.

## Does the encoder know the names?

One process on the GPU, 47 s, scores only. An earlier version of the text was scored. 17,645 of the 17,653 pairs of category and name in the built text have a score.

| Known pairs, independent half | Accepted | |
|---|---|---|
| Right | 354 of 360 | 98% |
| Unrelated category | 6 of 214 | 3% |
| Related category | 40 of 256 | 16% |
| **Close neighbor group** | 21 of 50 | 42% |
| **Invented name** | 32 of 60 | 53% |
| **Attribute in place of a kind** | 12 of 31 | 39% |
| Ambiguous | 17 of 27 | 63% |
| Valid second membership | 19 of 24 | 79% |

- **The score cannot tell whether a kind exists.** It accepts half of the invented names. It also rejects sure members, such as the lion as a wild cat. It alone decides about no name.
- The encoder rejected 730 names that also have no entry in WordNet. A web check of 60 of them found 7 without support, one more than the fixed limit. By the rule, all 730 left the text. Most were real kinds, so this costs some breadth and shifts the text slightly toward names that the encoder accepts.

**Where the knowledge is visible** (training names):

| | Names |
|---|---|
| The encoder listed the name itself, without seeing it | 2,216 |
| It did not list it, and accepts it when asked | 7,670 |
| Supported only by this text | 164 |
| Not scored | 24 |
| With images from earlier experiments | 0 |

- "Accepts" is weak evidence, because it also accepts invented names. The 2,216 are the only group with evidence from the encoder's own text.
- Names with demonstrated image capability are kept out by rule. They stay a separate reference for the evaluation.
- For most of these names, it is unknown whether Krea 2 can draw them.
- Transfer after training would show access to kinds that the encoder can represent. It would not show that only old knowledge was recovered.

## Overlap

Everything that training reads was checked: names, category phrases and requests.

| | Seen | Related | Absent |
|---|---|---|---|
| Near names | 137 | 197 | 585 |
| Far names | 126 | 280 | 747 |

- *Related* covers other spellings, plurals, other word order, wider and narrower names, second names of WordNet, and any mention in a request. No *absent* name has a trained second name in WordNet.
- 218 absent near names and 295 absent far names share a part of a word with a training name ("berry" in "blueberry"). They count as absent, and a result should also be given without them.
- No training text holds the phrase of a near or far category. The largest common share of names with one training category is 23%.
- **A shared head word is common:** 40 of 70 near and 45 of 87 far categories end with the same word as a training category ("... soup"). The far domains are new, the grammar is not.
- No request repeats a word, a part of a word or a WordNet synonym of its answers. Synonyms outside WordNet are not covered.

## Is it enough data?

**This is the main open concern.** In the [artificial world](learned-feedback-simulation.md), the choice worked for new categories only with many contexts for each kind.

| | Contexts | Kinds | Contexts for each kind | Valid in new categories |
|---|---|---|---|---|
| **This text** | 7,400 | 10,074 | **0.7** | Unknown |
| Artificial, weak | 2,048 | 3,277 | 0.6 | 36% |
| Artificial, good | 16,384 | 3,277 | 5.0 | 70% |

- The number of contexts lies between the two artificial cases. The contexts for each kind are near the weak one.
- An answer stands in 2.6 contexts on average, and 1,867 names stand in one only. No name dominates: the 20 most drawn names get 0.9% of all draws, and the effective number of names is 8,622.
- The plan of the training had assumed up to 38,000 contexts, drawn by the encoder.
- The artificial world is no measure for real states, because real contexts share meaning that it does not have. It only orders amounts of data. A failed transfer with this text would therefore not separate "too little data" from "no general operation". The planned smaller arm (512 categories) shows whether more data still helps.
- Contexts vary by structure (1,109), function (997), biology or physics (928), origin (922), use (546), habitat (224) and period (94). Style appears once. 79 pairs of requests have nearly the same answers. A category has 2.3 different types on average.

## Other limits

- 8,392 of 16,561 names rest on the writer alone. The random check suggests that about 3% of them lack support.
- 493 training requests join two properties. Some read stiffly ("from Mexico and that grows as tall columns").
- One spelling can stand for two things ("dishwasher" is a machine and a worker). The overlap counts them as one name.
- WordNet 3.1 was used for evidence and second names. Wikidata was not reachable. Pages on the web were opened only for the samples.

## Review files

Blind files, without class, score, split or decision:

- [Random sample, 150 relations](../../results/krea2-replacement-text/review/blind/relations.md)
- [Random sample, 60 inventories](../../results/krea2-replacement-text/review/blind/inventories.md)
- [Second sample by stated risks, 150 relations](../../results/krea2-replacement-text/review/blind/selected-relations.md)
- [30 relations for a person](../../results/krea2-replacement-text/review/blind/relations-for-a-person.md)

A reviewer should not open `review/key/`, `audit/` or this page before the reading is complete.

## Records

| Path in `results/krea2-replacement-text/` | Content |
|---|---|
| `statistics.json`, `overlap.json`, `splits.json` | Exposure, comparison, overlap, split |
| `membership-calibration.json`, `identity-sources.json` | Encoder check and classes of names |
| `web-check.json`, `web-check-rejected.json` | The two samples that were checked on the web |
| `audit/` | The writer's own reading, and the fixed limits applied to it |
| `first-scores/` | Output of the GPU process for the scored version |
| `review/` | Blind files and key |

Commands: `python -m semantic_expansion.slots.replacement` builds the text, `learned_feedback lists` and `audit` score and split it, `replacement_report` writes statistics and review files.
