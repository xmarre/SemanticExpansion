# Protocol: for which unseen names does Krea 2 Turbo draw the kind from a rebuilt state?

**Status: done. Fixed before the first image. [Result](../results/krea2-rebuilt-states-wide.md).** Plan: [`rebuilt-states-wide.json`](../../experiments/rebuilt-states-wide.json). Code: `semantic_expansion/slots/rebuilt_wide.py`.

## Questions

[The first test](../results/krea2-rebuilt-states.md) had three plants of one category.

1. How often does a state that the closed-form rule writes from 512 values draw its kind, where the exact state does?
2. Which value of the state forecasts success? Does the candidate limit hold (nearest name right, ratio at most 0.75)?
3. Did the constructor fail because its closing rows were removed, or because one token stood twice?

The kind is given in every arm. The choice from a generic prompt and diversity are **not** tested.

## Images: 55

| Part | Images | Seeds |
|---|---:|---|
| 20 unseen names × (`exact`, `rule-512`) | 40 | 2110 |
| Generic prompt of each of the five categories | 5 | 2110 |
| `constructor-closing`: constructor rows followed by *their own* closing rows. Coneflower, clover, robin | 6 | 2108, 2109 |
| `exact-doubled`: exact rows with the first token twice. Clover, robin | 4 | 2108, 2109 |

- Rows stand directly behind the projector of the text fusion, after `<prompt>,`. Except in `constructor-closing`, the closing rows come from the prompt alone.
- `exact` and `rule-512` of a name share noise, prompt rows, number of rows and batch.
- The controls use prompt and noise of the first test, so its images are their partners. Clover and robin have three tokens: the constructor writes four rows, and its first two stand for the first token.
- Krea 2 Turbo, BF16, 1024×1024, 8 steps, guidance 0, `mu` 1.15.
- Before the images, the encoder reads the 20 names again. The run stops if a stored exact state differs by more than 5%.

## Choice of the 20 names

`rebuilt_wide select` repeats the choice from committed measurements. No image was involved.

1. **Population:** 1,145 unseen names in 48 near and 48 far categories.
2. **Categories that a picture can decide:** kinds are single visible things that differ in shape. Left out are substances, dishes, actions, people, gods, colors, styles, places of many parts and kinds that differ in fine details only (tuna, sheep breeds, lichens). This was a judgment from the lists and not a calculation. The wildflowers of the first test are left out too.
3. **Four bands of the ratio:** below 0.55, to 0.75, to 0.85, above. Only categories with a name in each band stay: 17 categories in six domains, listed in the plan.
4. **Draw by hash:** three near and two far categories of five different domains, one name in each band. Long names have high ratios. A draw therefore needs three or more names of at least three tokens below 0.75. The first draw fits.

| Category | Domain | Below 0.55 | 0.55 to 0.75 | 0.75 to 0.85 | Above 0.85 |
|---|---|---|---|---|---|
| a column or pillar (near) | Culture and buildings | twisted column, 2 | caryatid, 4 | corinthian column, 4 | ionic column, 3 |
| a coral species (near) | Living things | leather coral, 2 | sea whip, 2 | organ pipe coral, 3 | elkhorn coral, 4 |
| a food container (near) | Household objects | milk jug, 2 | ketchup bottle, 3 | sardine tin, 4 | butter crock, 3 |
| a dancewear item (far) | Clothing | leotard, 3 | pointe shoe, 3 | ballet slipper, 3 | dance sneaker, 3 |
| a fire safety device (far) | Tools and machines | pull station, 2 | strobe light, 3 | sprinkler system, 3 | foam extinguisher, 3 |

*The number is the count of tokens.*

**What this sample cannot show**

- **It is not a random sample.** Half of the names lie above 0.75, against 20% of the population. Raw success over all 20 names is no estimate for unseen names. Values for the population are weighted by the share of each band (33%, 46%, 12%, 8%). They still assume that names of the usable categories stand for all names.
- **Nearest name.** By the stored measurements, all 20 names are nearest to the right name, so this forecast has no contrast here. In the population 2% are not.
- **Names of one token** are missing (8% of the population). They are the easiest case.
- Ratio and token count are related. Below 0.75 there are five names of two tokens, four of three and one of four. Above there are seven of three and three of four.
- **One seed for each name.** Nothing about stability over seeds.

## Labels

Copies are shuffled, reduced and renamed. The labeler gets no key.

**First pass, one image at a time, committed before the key is opened**

1. Name the main object freely, before the list of targets is applied.
2. Give the level for each target by the table, after the [visual label rules](../visual-labeling.md).
3. `identity`: `target`, `sibling` (another real kind of the category, with its name), `category` (right category, kind not decided), `other`, `none`.
4. `morphology`: `correct`, `partly_wrong`, `not_judgeable`. `hybrid`: features of two nameable kinds. `invented`: no real kind has this form. `quality`: `good`, `reduced`, `damaged`.

**Second pass, after the first commit:** each image beside the generic image of its category. `scene_kept`: `kept`, `partly`, `replaced` for background, light and style. The arm stays hidden.

| Target | Confirmed when visible | Not enough, or a look-alike |
|---|---|---|
| twisted column | Shaft turned like a screw or rope | Straight grooves; a decorative spiral band on a straight shaft is probable at most |
| caryatid | Standing female figure as the support, in the place of the shaft, under a capital or beam | Free statue; male figure |
| corinthian column | Capital with rows of acanthus leaves | Leaves together with large corner volutes: composite, ambiguous |
| ionic column | Capital with two large scroll volutes and no rows of leaves | Doric, composite |
| leather coral | Smooth fleshy body, folded or like a mushroom cap, with or without fine short polyps | Mushroom coral with radial plates; sponge |
| sea whip | Long thin whip-like rods, unbranched or little branched | Sea fan with a net; staghorn |
| organ pipe coral | Red parallel tubes in layers | Tube sponge; other red coral is absent |
| elkhorn coral | Broad flat branches like antlers | Thin round pointed branches: staghorn |
| milk jug | Jug or bottle with a handle or the usual milk bottle form, with milk or a milk label, or the plastic gallon jug | Ceramic jug without a sign of milk is probable |
| ketchup bottle | Bottle with red sauce and the usual form or a ketchup label | Red sauce bottle of another form is probable |
| sardine tin | Flat, mostly rounded rectangular tin with fish or a fish label | Closed flat tin without a sign is probable; round tin |
| butter crock | Lidded or open stoneware crock or butter bell with butter or a butter label | Crock without butter is probable |
| leotard | One-piece tight garment that leaves the legs bare | Unitard; tutu with skirt; swimsuit in a non-dance setting is probable |
| pointe shoe | Satin shoe with a flat hard toe box, or a dancer on the toe tip in such shoes | Soft ballet slipper |
| ballet slipper | Soft flat shoe without a hard toe box | Pointe shoe; street ballet flat is probable |
| dance sneaker | Sneaker with a split sole or a visible dance spot at the toe | Common sneaker is probable at most |
| pull station | Wall box with a handle to pull, or marked as such | Break-glass button box is probable; smoke alarm |
| strobe light | Alarm device with a clear flash lens, or a flash lamp | Beacon with a colored dome is probable |
| sprinkler system | Sprinkler head with deflector on a pipe or ceiling | Smoke alarm |
| foam extinguisher | Extinguisher with a foam label, the cream band, or foam coming out | Extinguisher without such a sign is probable at most |

For coneflower, clover and robin, the criteria of the first test apply.

**Limits of the blinding:** the labeler is the language model that designed the test. It knows the targets and the hypotheses. Two images of one name are easy to recognize as a pair. The control images show plants, so they are recognizable as controls, but not which control.

## Analysis, fixed

Everything is given for confirmed labels and, beside it, for confirmed or probable ones. Confirmed is primary.

| Value | Definition |
|---|---|
| Exact success | Exact images with their target, of all names |
| Reconstruction, unconditional | Rebuilt images with their target, of all names. Raw, by band and weighted |
| **Reconstruction where the exact state works** | Primary. The same, only for names whose exact image shows the target |
| Generic baseline | Targets that appear in the generic image of their category. The primary value is repeated without them |
| Other values | Siblings, category only, morphology, hybrids, invented forms, quality, kept scene, for each arm |

- Paired counts for each name: both, only exact, only rebuilt, neither.
- 95% intervals: Wilson for rates, names drawn again within bands for weighted rates.
- **Forecasts**, for names whose exact image works: ratio, distance (mean angle), relative error, error inside the 512 main directions, tokens. For each, the area under the curve with a permutation test. Six forecasts and few names: only a strong effect shows, and these tests are **exploratory**. Domains get a table and no test.
- **The candidate limit is tested as it is.** No new limit is fitted. If the data suggest another value, it is named as a hypothesis for new images.

The geometry of all states is calculated from the states that are placed, and it is committed before the images.

| Result, where exact works | Reading |
|---|---|
| Fewer than 12 of 20 exact images show the target | Too few usable names. Counts only, no verdict |
| Below the limit at least 75% succeed, and above it at least 40 points fewer, one-sided p < 0.05 | **The limit forecasts images** |
| Below the limit at least 75%, no such difference | The limit is safe but too strict, or useless. The rule works in the whole range that was tested |
| Below the limit less than 50% | **The limit is refuted** |
| Else | Open |

**Between categories:** the limit transfers if every category has at least as much success below it as above it, and at least one success below. With two names on each side, this can refute a transfer and hardly prove one.

| Result | Then |
|---|---|
| At least 75% below the limit, where exact works | Reconstruction is not the main obstacle for such codes. The next experiment tests the **choice** |
| 25% or less | Reconstruction stays the main obstacle |
| Between | Both stay open. The choice can be tested only on codes for which the image is likely |

| Control | Reading |
|---|---|
| `constructor-closing`: at least 5 of 6 | The first failure came from the test. Route A is again a candidate |
| 1 or fewer | This constructor fails in its own form too |
| 2 to 4 | Undecided |
| `exact-doubled`: 3 or 4 of 4 | A doubled token does no visible harm |
| 0 or 1 | A doubled token alone can cause the failure for clover and robin |

If `constructor-closing` succeeds, its closing rows may hold the kind by themselves. The test does not separate this.

## The number of tokens

The rule is told the true number of tokens. The constructor always writes four rows. **This is an advantage of the rule that no runtime design may have.** The comparison of the two is therefore not a fair comparison of routes. Before the images, a linear rule on the CPU forecasts the number from the same 512 values, fitted on trained names. This shows whether the code holds the number. It does not show that a code from a *selector* holds it.

## Budget

**12 minutes for one GPU process, loading included.** The program stops by itself at 11 minutes, and an outer limit ends it at 12. Estimate: 8 minutes. No training, downloads or installations.
