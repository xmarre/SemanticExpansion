# Names that do not fit: classes of failure, and five instructions that do not repair them

**Result: no tested instruction or sampler is a clear improvement. The current one stays.** 880 new names, 16 fresh prompts, two blind raters, rule fixed before the run ([protocol](../experiments/krea2-candidate-instructions.md)). The phrase decides far more than the instruction: valid names range from 18% (*a cake decoration*) to 96% (*a string instrument*), but only from 66% to 74% between the arms.

186 s of GPU time for the text encoder, no images.

## 1. Why saved names fail

384 saved draws of the twelve earlier prompts, 32% not usable. Classes from the rater notes, assigned by the author ([code](../../results/krea2-candidate-instructions/failure_classes.py)).

| Class | Saved draws | Current method, 128 new draws (rater A) | Example |
|---|---:|---:|---|
| Real thing, no kind of the phrase | 13% | 15% | *Harmonica* for a music accessory, *Axe* for a blunt weapon |
| Invented or malformed | 14% | 8% | *Coconut King Parrot*, *Hair irony* |
| Too general | 2% | 5% | *Storage box* |
| Conflict with the scene | 1% | 2% | *Mower* that leans against a wall |
| Sentence or wrong number | 1% | 2% | *Bulk carrier is excluded.*, *Madeleines* for one pastry |
| Unfinished | 2% | 2% | |
| **Valid** | **68%** | **67%** | |

- **Wrong category and invented names hold four fifths of the loss.** Conflicts with the scene and grammar are rare, so an instruction for them can gain little.
- Redundancy is a second loss only without a fixed pool: 37 of 142 valid names of the two random-seed rules repeat a kind within eight draws (fixed pools: 5 of 120). This is a property of separate draws and no failure of the names.
- Many failures are near the border of the category (*Spear* as a blunt weapon, *Cheesecake* as a pastry). Their pictures can still be useful.

## 2. Controlled comparison

| Arm | Different valid kinds in 8, A / B | Valid, A / B | Repeated names | Seconds for a name |
|---|---:|---:|---:|---:|
| **Current method** | 4.94 / 4.81 | 67% / 66% | 2 | 0.21 |
| One branch: strongest tokens after the first other one | 4.94 / 5.06 | 66% / 68% | 0 | 0.21 |
| No sentence with sixteen kinds | 4.44 / 4.63 | 70% / 70% | 15 | 0.17 |
| Substitution: a kind that keeps every other statement true | 4.31 / 4.63 | 70% / 73% | 20 | 0.19 |
| Substitution and one branch | 5.00 / 5.25 | 74% / 77% | 15 | 0.18 |
| Known, recognizable and clearly different kinds | 4.63 / 4.38 | 66% / 63% | 5 | 0.18 |

The rule needed 0.75 more kinds for rater A with a corrected p below 0.05. The best arm has +0.06 (standard error 0.43), and every corrected p is above 0.5. Differences below about one kind for each prompt cannot be excluded.

- **Sixteen alternatives:** the sentence is not shown to help the number of kinds (+0.50 and +0.19). It does keep the encoder from repeating excluded names: 2 repeats against 15.
- **Substitution:** the direction for validity is positive, but the encoder then ignores the exclusions more often (*Black tuxedo* five times in eight).
- **One branch:** fewer invented names (6 against 10 for A, 5 against 11 for B), as the reason for this arm predicted. Unfinished answers rise from 2 to 7, six of them in one prompt. The net gain is zero to small.
- **Known kinds:** a direct request for established names gives no more valid names. Wrong categories increase (24 against 19, B 28 against 19).
- **Substitution and one branch** has the best values in every column except repeats. It is the only arm worth a larger test, and its likely gain in kinds is small. For a decision, this is an inconclusive result and no reason to change the node.

## 3. Do exclusions lower validity?

Same prompts, same noise, places 1 to 7:

| | With earlier names excluded | Nothing excluded |
|---|---:|---:|
| Valid, A / B | 65% / 65% | 72% / 75% |
| Different valid kinds, A / B | 4.3 / 4.3 | 3.0 / 3.2 |

**Probably a little, and the exchange is worth it.** The loss is 7 (A) and 10 (B) points, with 95% intervals from about −20 to +6 and −24 to +4. The gain is 1.3 and 1.1 different kinds (p = 0.03 and 0.09). The large difference in the earlier random draws (19 of 20 against 123 of 172) is not confirmed at that size. The exclusions stay.

## 4. What follows

- **Wording is not the lever.** Five clearly different instructions and samplers move validity by a few points. A longer search over wordings would fit noise.
- **The phrase is the lever that a user has.** *A string instrument*, *a hair accessory* and *a Native American object* give 80% valid names or more. *A cake decoration*, *a pest control item* and *a blunt weapon* fail often, because the encoder reads a phrase by association and not by definition.
- **Earlier checks inside the encoder do not solve this.** Its probabilities and its own yes-or-no answers did not separate valid from wrong names ([every token](krea2-every-token.md)). No threshold was fitted here.

## Limits

Both raters are the same language model in separate runs. They agree on valid or not for 95% of the names, and shared errors are possible. Sixteen prompts, one noise table. The arm `known` changes two texts together. The names were copied by hand from the computer that ran the test and checked against checksums of the original answers.

The check of the evaluation contract has no form for a plan without images and refuses this one, so it did not guard the run. No image seed was used.

Files: `results/krea2-candidate-instructions/` (`draws.jsonl`, `names.jsonl`, `labels-a.jsonl`, `labels-b.jsonl`, `rating.md`, `score.json`, `score.py`, `explore.py`, `arms.py`, `failure_classes.py`, `seconds.json`).
