# Synthetic tests of the choice

How must the choice of a kind be trained so that it works for a category that training never saw? This was tested in an artificial world where the right answer is known. **CPU only. These numbers say nothing about Qwen3-VL or Krea 2.** They compare objectives and kinds of training data, and they find faults before a GPU run. Design: [learned-feedback.md](../architecture/learned-feedback.md).

Code: `python -m semantic_expansion.slots.selection_simulation`. Data: `results/learned-feedback-simulation/`.

## The world

- 4,096 kinds in 64 areas, as unit codes with 32 values. A category is 16 neighboring kinds. Categories overlap, as real ones do.
- The context of a category is a weighted sum of patterns of its kinds, plus noise. This imitates a state before a choice.
- One fifth of the kinds never trains.
- An answer is *valid* if its code is clearly nearest to one valid kind: at most 0.6 of the distance to the next kind.
- 48 new categories with 64 draws each. A reader that knows every kind of the world reaches 81 to 91% valid answers. The context therefore holds the information.

## Result

**One list for each category does not teach the choice, whatever the objective. Many contexts with the matching answers do.**

### One list for each category

Valid answers in seen and in new categories. Two seeds, one value for each.

| Objective | Categories | Steps | Seen | New |
|---|---|---|---|---|
| Assignment, as in the first trained module | 128 | 2,000 | 68%, 65% | 4%, 3% |
| | 2,048 | 2,000 | 6%, 8% | 5%, 4% |
| Energy distance | 128 | 2,000 | 4%, 4% | 1%, 1% |
| | 2,048 | 2,000 | 1%, 1% | 1%, 1% |
| Energy distance with a critic for real kinds and for the category | 128 | 2,000 | 7%, 5% | 1%, 1% |
| | 2,048 | 2,000 | 1%, 1% | 1%, 1% |
| **Combined codes, likelihood** | 128 | 2,000 | **96%, 97%** | 8%, 7% |
| | 2,048 | 2,000 | 11%, 11% | 3%, 4% |
| | 128 | 4,000 | 96%, 98% | 10%, 8% |
| | 512 | 4,000 | 86%, 89% | 10%, 9% |
| | 2,048 | 4,000 | 51%, 51% | 4%, 6% |
| | 2,048 | 16,000 | 79% (one seed) | 6% |

- **Only combined codes commit to one kind.** With distances, most answers lie between kinds.
- **More categories alone do not help here.** From 128 to 2,048 categories the value for new ones stays between 3 and 10%, also with eight times the steps.
- **Equal steps mislead.** At 2,000 steps, 2,048 categories look like a failed training (11% seen). At 16,000 steps the lists are stored (79%), and new categories still fail. The two causes need two different comparisons.
- Unlisted valid kinds of seen categories are almost never drawn (at most 0.7%). The lists are copied.

### Many contexts with their own answers

The answers now follow the context: a kind is drawn with its weight in the context. All rows use 2,500 steps, one seed.

| Contexts | From places | Teacher | Steps | Valid | Effective kinds | Valid, T = 0.5 | Effective kinds, T = 0.5 |
|---|---|---|---|---|---|---|---|
| 2,048 | – | draws | 2,500 | 36% | 1.4 | 45% | 1.1 |
| 16,384 | – | draws | 2,500 | 70% | 2.5 | 81% | 1.6 |
| 16,384 | 2,048 | draws | 2,500 | 65% | 2.6 | 75% | 1.6 |
| 131,072 | – | draws | 2,500 | 60% | 5.2 | 87% | 3.3 |
| never repeated | – | draws | 2,500 | 60% | 5.7 | 88% | 3.2 |
| 16,384 | 2,048 | set | 2,500 | 65% | 2.2 | 74% | 1.5 |
| 2,048 | – | list | 2,500 | 27% | 1.5 | 33% | 1.0 |
| 16,384 | – | list | 2,500 | 49% | 2.7 | 57% | 1.6 |
| 16,384 | 2,048 | set | 2,500, stopped at 800 | 42% | 3.7 | 61% | 2.1 |
| 49,152 | 3,072 | set | 2,500 | 58% | 4.5 | 81% | 2.5 |
| 49,152 | 3,072 | set | 2,500, stopped at 2,400 | 56% | 4.5 | 76% | 2.5 |
| 16,384 | 2,048 | set | 800 | 52% | 3.9 | 72% | 2.3 |
| 16,384 | 2,048 | set | 2,500, dropout 0.3 | 59% | 4.2 | 74% | 2.6 |

*Draws*: kinds follow their weight in the context. *Set*: evenly from the different kinds of 12 draws, as the planned real data do. *List*: evenly from a random half of the valid kinds, whatever the context prefers. T is the temperature of the draw. The number of kinds comes from 64 draws, and the reference has 5.1 effective kinds.

**Eight times as many kinds** (32,768 in 512 areas, contexts never repeated, draws). The reference reaches 93%.

| Steps | Valid | Valid, T = 0.5 | In the right category, T = 0.5 | Not clear, T = 0.5 | Effective kinds, T = 0.5 |
|---|---|---|---|---|---|
| 2,500 | 2% | 9% | 82% | 91% | 1.0 |
| 8,000 | 8% | 30% | 77% | 70% | 1.8 |
| 2,500, 12 code levels in place of 6 | 2% | 9% | 86% | 91% | 1.2 |

The 32,768 kinds are not nearer to each other than the 4,096 kinds: the nearest other kind is at 0.53 of the distance of two random kinds in both worlds. The larger world has more kinds, and each is drawn eight times less often.


- **The choice transfers to new combinations.** With another prompt's context, at most 0.4% of the answers are valid, so the prompt decides.
- **The number of different contexts matters most.** From 2,048 to 16,384 contexts the valid share doubles (36 to 70%). From 16,384 to 131,072 mostly the number of kinds grows (1.6 to 3.3 at T = 0.5).
- **Contexts that vary a few places are nearly as good as free ones** (65 against 70%). Narrower requests for known categories are thus a cheap source.
- **Drawn answers teach better than lists** at the same number of contexts (70 against 49%, and 36 against 27%). A set of drawn answers is about as good as single draws.
- **Training for too long loses kinds.** With 16,384 contexts, 800 steps give 2.3 effective kinds and 2,500 steps give 1.5, at about the same valid share (T = 0.5). Dropout does the same. Weights taken from the middle of a training are worse (61% valid) than a complete short training (72%).
- **Three times the contexts give more of both:** 81% valid and 2.5 effective kinds.
- **More kinds are much harder.** With eight times the kinds the module finds the right category, but its codes mostly lie between kinds. Longer training helps and is still far from the reference. A finer code (12 levels) does not help after 2,500 steps, so the code is not the first limit there. Too few draws for each kind is the leading explanation. A finer code with a longer training was not tested.
- **A kind that never trains is almost never written.** It would be 17% of the answers of the reference, and the module gives 0%. Transfer here means known kinds in new categories, and not new kinds.


### Known bad answers

Each signal was calculated for sets of answers with a known fault, in 48 new categories, with a critic trained on 2,048 categories. The table shows how often the fault is rated worse than valid kinds that no list holds.

| Fault | Assignment | Energy | Critic: real kind | Critic: category | Energy and critics |
|---|---|---|---|---|---|
| Category average | 0% | 100% | 90% | 0% | 100% |
| One kind repeated | 69% | 100% | 8% | 31% | 100% |
| Blends of two kinds | 0% | 15% | 69% | 8% | 44% |
| Random, with the usual spread | 10% | 2% | 77% | 31% | 35% |
| Kinds of another category | 100% | 100% | 17% | 100% | 100% |
| Noise without a new kind | 60% | 100% | 25% | 38% | 100% |

- **The assignment loss prefers the average and blends to valid unlisted kinds.** This repeats the fault that was found after the first training.
- No signal alone and not the sum rejects blends reliably. The critic for real kinds orders 77% of the pairs of a new category correctly, and 50% is chance.
- **The design therefore uses no distance and no critic for the choice.** Combined codes avoid averages by their form.

## Consequences for the design

| Finding | Change |
|---|---|
| Distances accept averages or blends | The selector uses likelihood over combined codes only |
| One list for each category is copied | Narrower requests with drawn answers. The arm `lists only` tests this on real states |
| 16,384 contexts give few kinds | 12 requests with 8 answers for each category, in place of 6 with 12: up to 38,000 contexts, and the wordings of the categories |
| Long training loses kinds | Dropout 0.3, and the number of steps is chosen on dev categories by a second, complete training |
| Many kinds need more steps | Up to 12,000 steps in place of 6,000. The dev categories decide the number |
| Kinds that never train are not written | Withheld names test the constructor. The selector is judged on valid kinds, and the share of new ones is only reported |

**Not covered:** all answers in this world are right, and none copies its context. The first real training text failed in both points ([result](krea2-learned-feedback.md)).

**Main risk:** the real data hold tens of thousands of names. If each kind is drawn as seldom as in the world with 32,768 kinds, the selector finds the category and no clear kind. The protocol reports the share of clear kinds and the category apart, so this case can be seen.

**Second risk:** the protocol asks for at least 4 different valid kinds from 32 seeds. The simulation gives about 4 with this amount of data, from 64 draws at T = 0.5. A narrow but correct choice is therefore a likely outcome, and the protocol reads it as an own case.

## Limits

- An artificial world with a simple superposition. The real state is not known to have this form.
- The two studies differ in more than the data: size of the code, a fixed or predicted centre, batch and learning rate. The rows `list` and `draws` of the second table use one model and are the fair comparison of the teachers.
- The values of the second study have one seed. Differences of a few percent are not established.
- An error in a first version of the second study joined contexts with foreign answers. The control with another prompt's context showed it, because it gave the same values. A test now covers it, and all rows were calculated again.
