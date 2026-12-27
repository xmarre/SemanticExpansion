# Independent review of the replacement text: adjudication

**Outcome.** The frozen text passes all eight fixed limits in an independent reading, too, with every "unsure" counted against it. Fifteen wrong relations of training categories are confirmed and removed in a separate amendment. Splits, test categories and limits do not change. All counts of the review reproduce. No images.

- Reviewed text: commit `a39029a`, `training/replacement/frozen/entries.json`. It stays unchanged.
- Review: [independent-review.md](../../results/krea2-replacement-text/audit/independent-review.md), written by another language model that read the blind samples without the key. It is no reading by a person.
- Amendment: `training/replacement/amendment-1/` (`changes.json` with reasons and sources, `entries.json` as the text of the training).
- Code: `semantic_expansion/slots/amendment.py` (removal), `semantic_expansion/slots/diagnosis.py` (counts below).

## Fixed limits, read twice

| Question | Needs | Writer of the text | Independent reader, unsure = wrong |
|---|---|---:|---:|
| Belongs to the category | At least 80% | 100% | 96.7% |
| Fits the request | At least 75% | 98.7% | 89.3% |
| Request is a real restriction | At least 80% | 98.0% | 97.3% |
| Request gives the kind away | At most 5% | 0% | 0.7% |
| Established kind | At least 90% | 99.3% | 99.3% |
| Specific and visible | At least 85% | 98.0% | 98.0% |
| Repeated answers | At most 20% | 0.9% | 0.5% |
| Wrong names in lists | At most 20% | 1.0% | 5.2% |

Both readers are language models. Their agreement does not replace a person.

## Single findings

**Confirmed as wrong and removed**

| Finding | Relation | Reason |
|---|---|---|
| H001, extended | Red wood ant, carpenter ant, weaver ant as "a stinging insect" | They belong to the [Formicinae](https://en.wikipedia.org/wiki/Formicinae), which have no functional sting. The review named only the first |
| H010 | Oilbird as "a cuckoo or nightjar" | [Own family and order](https://en.wikipedia.org/wiki/Oilbird), related to nightjars |
| R122, extended | Vellum and parchment as "a paper type" | The request asks for what was written on before printing. That is [prepared animal skin](https://www.archives.gov/preservation/formats/paper-vellum.html). Modern paper also carries the name "vellum", so the pair alone is ambiguous, but the request is not |
| R084, extended | Tile bit and glass bit for "a drill bit used for brick and stone" | A maker names [glass, tile and ceramics](https://www.irwin.de/uploads/eu/products/brochure/8_masonry_drilling.pdf). Both stay in the category. Some products are also sold for stone, so this is the weakest case |
| L12 | Rowing machine as "a gym exercise" | A device. It stays under "a piece of gym equipment" |
| L35 | Darts and slot machine as "a table game" | No table, and a machine that casinos separate from [table games](https://en.wikipedia.org/wiki/Table_game) |
| L48 | Billboard and traffic light as "a traffic sign" | Advertising and a signal, no [sign that instructs or informs road users](https://en.wikipedia.org/wiki/Traffic_sign) |
| L01, two of three | Injection vial and cream tube as "a pill or dosage form" | Containers. The [form](https://en.wikipedia.org/wiki/Dosage_form) is the injection or the cream |

**Kept, because the boundary of the category decides**

| Finding | Relation | Reason |
|---|---|---|
| L42 | Twinset as "a sweater" | A [set of cardigan and pullover](https://en.wikipedia.org/wiki/Twinset). The picture shows sweaters |
| L01 | Powder sachet as a dosage form | The single dose is the unit that is taken |
| L16 | Lazy Susan as "a serving dish" | A turntable. The category also holds boards, stands and trays |
| L17 | Sloppy joe as "a burger or hot dog" | Loose meat in a burger bun |
| R121 | Haboob as a storm | Sources call it a [sandstorm and a dust storm](https://en.wikipedia.org/wiki/Dust_storm) |
| R130, H056 | Gigue, drum and bass | Real kinds without a direct look. They are weak targets for images and no wrong relations |
| L04, L11, L14 and others | Popping, fog machine, sage | Marked as unsure by the review. L11 and L14 are test categories, and test lists do not change |

**Effect of the amendment**

- 8 training categories change. 13 names leave one category, 6 of them stay in others, and 7 disappear from the training. 2 more names leave one request. 3 requests keep fewer than two answers and disappear.
- 10,067 trained kinds in place of 10,074, and 4,325 requests in place of 4,328. Every category keeps at least 8 names.
- Oilbird and vellum are now unseen names. Both also stand in judged far categories ("a cave animal", "a book cover finish"), so two test names change from *seen* to *absent*.
- The member check had scored the frozen text. Removals need no new scoring.

**Not covered:** the review read 150 relations and 60 lists. The same kinds of errors exist elsewhere in the text at about the measured rate.

## How many contexts does a kind have?

| Narrower requests with this kind | Kinds, frozen text | Share |
|---|---:|---:|
| 0 | 1,936 | 19.2% |
| 1 | 4,275 | 42.4% |
| 2 | 2,249 | 22.3% |
| 3 or 4 | 1,322 | 13.1% |
| 5 or more | 292 | 2.9% |

- 10,074 trained kinds, 4,328 narrower requests, 14,746 relations between them. 61.7% of the kinds have at most one narrower request.
- **354 requests only join two others with "or".** They repeat restrictions. Without them, 67.8% of the kinds have at most one restriction of their own, and 9.7% have three or more.
- The three wordings of a category ("a dog breed", ...) are paraphrases and are not counted above.
- 84% of the kinds stand in one category only.

**Consequence.** For most kinds, training shows the category and at most one restriction. If the choice does not transfer, this is a leading explanation beside the architecture, and it must be tested before more categories are added.

## What does the checkpoint selection measure?

The number of selector steps comes from the loss on 41 dev categories. This loss uses only kinds that training knows: 28 categories, 100 relations, 11 categories with at least four trained kinds. 13 categories have no part.

It therefore measures **whether a new prompt gets the right trained kinds**, that is recombination. It says nothing about kinds that never train. The rule stays as fixed before the run. Beside it, each arm records the loss on new kinds of dev categories and on the 13 categories, after the right prompt and after the prompt of another category. These values choose nothing.

## How near are the test categories to the training?

| Judged categories | Near | Far |
|---|---:|---:|
| Categories | 48 | 48 |
| Last word also ends a training category | 31 | 26 |
| At least four trained kinds in the list | 8 | 4 |
| Domains | 36, all in training | 12, none in training |

8 of the 48 far categories are cosmetics, and the five largest domains hold 29. Results are therefore also given for each group and each far domain. The 48 categories stay the primary set.

## Reproduce

```
python -m semantic_expansion.slots.amendment --out FOLDER
python -m semantic_expansion.slots.diagnosis text --out FOLDER
```
