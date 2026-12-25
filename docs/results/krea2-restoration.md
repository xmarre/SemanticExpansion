# The network learns to restore kinds it saw, and pulls unseen kinds away from themselves

**Fixed verdict: nothing is restored.** The network chosen on dev categories makes no output of a real selector valid *and* clear in 60 unseen categories (0 of 300 for the clean-code flow, 0 of 300 for its random residual). It also costs about 0.1 of the valid answers.

**Exploratory, at the last training step: this is memory.** Trained kinds are restored from 60° noise: 0 → 40 to 43% clear with the right kind. Unseen kinds go 0 → 0%, and even their *recognition* falls from 93 to 66%.

**Consequence: conditional flows on this code space and later denoising move down the list.** The next candidate makes the choice inside the frozen image transformer.

[Protocol](../experiments/krea2-restoration.md), fixed before the run. One training, 20,000 steps, 115 s of GPU time with loading and evaluation (of 300 s). No images, no encoder pass. 25 reserved categories stay unread.

## Is the test clean?

| Check | Result |
|---|---|
| Training kinds | 10,067 before, **9,093 after**: 301 the same kind, 630 other spelling or narrower or broader name, 43 too close in meaning |
| Smallest angle between a training kind and a held kind | 25.03° |
| Input of the network | One code. No prompt, category or list |
| Saved answers of the clean-code flow | 660 of 660 repeated |
| Answers read without their source | 386 new pairs. 112 of 114 repeated pairs with the same verdict on *valid* |

## What is a clear code?

| Exact codes | Same kind | Ratio, median | 75% below | 90% below |
|---|---:|---:|---:|---:|
| Training categories | 94% | 0.58 | 0.73 | 0.83 |
| Far categories | 93% | 0.62 | 0.74 | 0.87 |

**0.74 is too strict to describe exact codes:** one in four real kinds misses it. The wider limit of the fixed rule, 0.825, fails its own check, because 14% of even mixtures of two siblings pass it (10% allowed). So 0.75 stayed, with 4% of the mixtures. **No single limit separates real kinds from mixtures well.** The verdict does not hang on it: the median ratio of the real outputs stays at 0.98 before and after.

## Restoration of known kinds

Same kind and clear, even noise. In brackets: same kind, clear or not.

| | Untouched | Network, chosen | Network, last step | Linear | Nearest training kind |
|---|---:|---:|---:|---:|---:|
| **Trained kinds**, 60° | 0 (92%) | 3% (88%) | **40% (88%)** | 0 (90%) | 75% (95%) |
| **Unseen categories**, 60° | 0 (93%) | **0 (89%)** | **0 (66%)** | 0 (89%) | 0 (0%) |
| Unseen categories, 45° | 11% (95%) | 18% (90%) | 2% (68%) | 15% (91%) | 0 (0%) |
| Unseen categories, exact codes | 75% (95%) | 63% (92%) | **26% (81%)** | 61% (92%) | 0 (0%) |

- Noise along real differences gives the same picture.
- At 45°, the chosen network is 0.03 better than a linear forecast. That is general smoothing, not a choice of a kind.
- **Exact codes are damaged:** they keep their kind, but fewer stay clear. The network does not see that nothing is missing.
- **The right kind is not lost at 60°.** It is still the nearest reference in 93%. Only a look into a list finds it. The network does not know this kind.

## Mixtures in unseen (far) categories

| Mixture | | Listed and clear | First / second / another kind |
|---|---|---:|---|
| Two siblings, 50:50 | untouched | 5.5% | 47 / 44 / 9% |
| | network, chosen | 3.8% | 43 / 43 / 14% |
| | network, last step | 1.1% | 30 / 30 / 40% |
| Kind and related kind outside the list, 50:50 | untouched | 0.1% | 25 / 73 / 2% |
| | network, chosen | 0.1% | 14 / 81 / 5% |

For training categories, the last step resolves 35% of the even sibling mixtures into one clear listed kind (4% untouched). The network can commit to kinds that it stores. **For unseen mixtures it moves to a third kind or out of the category.**

## Real outputs of the selectors

60 unseen categories, 5 seeds, blind reading.

| Source | Treatment | Valid | Valid and clear | Different valid kinds | Kinds from the network's training | Contradictions | Unrelated |
|---|---|---:|---:|---:|---:|---:|---:|
| **Clean-code flow** | untouched | **0.61** | 0 | **1.98** | 0.36 | 0.06 | 0.04 |
| | **network, chosen** | **0.51** | **0** | **1.62** | 0.50 | 0.08 | 0.02 |
| | network, last step | 0.35 | 0.003 | 1.00 | 0.75 | 0.09 | 0.03 |
| | linear | 0.57 | 0 | 1.78 | 0.41 | 0.06 | 0.05 |
| | nearest training kind | 0.19 | 0.13 | 0.55 | 0.99 | 0.08 | 0.04 |
| **Random residual** | untouched | 0.58 | 0 | 1.98 | 0.40 | 0.04 | 0.18 |
| | **network, chosen** | 0.47 | **0** | 1.50 | 0.51 | 0.06 | 0.16 |
| | network, last step | 0.21 | 0 | 0.78 | 0.81 | 0.07 | 0.46 |
| **Linear anchor**, one answer | untouched | **0.85** | 0 | – | 0.23 | 0.03 | 0.02 |
| | network, chosen | 0.68 | 0 | – | 0.35 | 0.07 | 0.02 |

Loss of valid answers: −0.10 [−0.15, −0.05] for the flow, −0.11 [−0.17, −0.05] for the random residual. **Every fixed limit for clarity, validity and variety fails.** The limits for contradictions and unrelated kinds hold.

## Synthetic and real errors differ

At 60°, noise puts a code as far from its nearest kind as the flow does. The shape is different:

| Far categories | Distance to the nearest kind | Ratio | Distance to kind 50, against the nearest | Part in the 64 strongest directions |
|---|---:|---:|---:|---:|
| Exact codes | 0.54 | 0.64 | 2.18 | 0.43 |
| Even noise, 60° | 1.07 | 0.92 | 1.20 | 0.21 |
| Noise along real differences, 60° | 1.07 | 0.93 | 1.18 | 0.47 |
| **Clean-code flow** | 1.07 | **0.987** | **1.13** | 0.48 |
| Its random residual | 1.06 | 0.985 | 1.13 | 0.52 |
| Linear anchor | 0.93 | 0.979 | 1.21 | 0.64 |

**A noisy code still says which kind it was. A selector output says only which region it is in.** Many kinds are almost equally near. There is no hidden kind to restore, so the missing part must be *chosen*, by something that knows the kinds.

## Why only trained kinds?

| Cause | Evidence | Reading |
|---|---|---|
| **Memory** | Trained kinds improve with every form of noise, unseen kinds with none at the matched angle. More training makes unseen kinds worse | **Main reading** |
| Too little support | Unseen kinds at less than 40° from a training kind are not restored either. The median distance of a kind to its *nearest* neighbor is 49°, so kinds are isolated points | Probable. Smoothness between them is hardly learnable from 9,093 points |
| Other corruption than in training | Real outputs are flatter than noise | Real, but not enough: the network also fails on its own form of corruption |

The failure counts against this network, this training and about nine thousand kinds. **It does not show that the code space is unsuited or that a continuous choice is impossible.**

The dev choice took the first look and the weakest intervention. Its criterion rewards a network that changes little. Every later look was worse on dev categories, so this does not hide a success.

## Assessment

**Three separate experiments agree.** [Conditional flows](krea2-clean-code.md) sharpen trained categories only. [Selector codes with a weakened category](krea2-weakened-codes.md) stay without a clear gain. A denoiser without a condition stores its kinds. In each case the small network had to *supply* the kind. That knowledge sits in the frozen model.

**Category words do two jobs.** They hold the category, and they pull toward a prototype (visor, screwdriver handle, banana-like plant). Weakening the words weakens both. The separation should therefore take place where the prototype appears, and leave the words alone.

| Place for the choice | For it | Against it | Rank |
|---|---|---|---|
| **Image transformer, image states before about block 8** | It draws unseen kinds when asked. Words stay untouched, so the category stays | Other pictures are not other kinds. Quality can fall. Pushes in steps 0 and 1 gave few new plants, see below | **1** |
| Transformer response to extra category rows, along its strongest directions | Extra rows are an entry that [works for names](krea2-rebuilt-states.md). Close to published work on concept directions | Needs gradients through the whole model. The strongest directions can be color or view | 2, if 1 gives only views |
| Inside the frozen encoder | Has words and kinds | Its first output token is a fragment (8% valid) and whole names reach 37%. Sampling its tokens is prompt expansion | 3 |
| More flows or denoisers on codes | Fast | This result | 4 |

### Recommended architecture: a seeded choice inside the image transformer

1. **Constraint:** all text rows stay as they are.
2. **Prototype:** in blocks before about block 8, weaken only the part of the image states that hardly depends on the diffusion seed.
3. **Choice:** the semantic seed adds noise along the directions that the same states already use. The diffusion seed stays free.
4. Both act through steps 2 to 7 of 8 with one unchanged semantic direction. The transformer finishes the kind. A later learned part would set place and strength, not the kind.

Published parts, both without training: [DAVE](https://www.alphaxiv.org/abs/2606.06813) weakens the shared mean of image states in early steps, and [STRIDE](https://arxiv.org/abs/2605.11494) adds noise along the main directions of early blocks, also in distilled models with few steps. [ELROND](https://arxiv.org/abs/2602.10216) finds directions of variation for one concept from gradients. **All three report mainly image and feature diversity. In the parts read here, none counts valid subordinate kinds.** Read from the pages, not reproduced. None was tested on Krea 2.

#### Why not only the first steps?

The published methods act early. Earlier tests with tropical plants on Krea 2 Turbo speak against that as the only window:

| Test | Steps 0 and 1 | Steps 2 to 7 |
|---|---|---|
| [Complete named text](krea2-place.md) | Named plant in 1 of 8. Sets the scene | **7 of 8**, plain scene mostly kept |
| [Text rows after block 7](krea2-place-late.md) | 2 of 8 | 5 of 8 |
| [Larger seed differences in text rows](krea2-amplify.md) | New listed plant in 2 of 32, random push 4 of 32. Default plant in 64 of 64 | Not tested |

- **A short window is weak also later:** named text only in steps 2 and 3 gives 2 of 8, only in steps 4 to 7 1 of 8. So the change must probably last.
- **Name rows act mostly in blocks 8 and 10** (descriptive). A change should be present before them.
- These tests *supply* a plant or push *text* rows. They do not show where an unguided choice in *image* rows forms, so the early window stays as one arm.
- Random pushes mostly repeated the same few plants. One other plant that returns for each seed is a new default and no wider choice.

### Smallest decisive experiment

**Not authorized. Does seeded change inside the transformer give other valid *kinds*, or only other pictures?**

- Three simple categories without *or*: tropical plants, a military hat, a piece of laboratory glassware. One prompt, **one fixed diffusion seed**, four semantic seeds.
- Three arms with 12 images each: **own directions in steps 2 to 7**, **plain noise in steps 2 to 7**, **own directions in steps 0 and 1**. All change the velocity equally at their first active step. The total change is reported.
- Reference: existing images of the generic prompt with other diffusion seeds, compared at equal numbers of images. They have the same settings, else the category is replaced before the run.
- Turbo, 36 images, at most 6 GPU minutes with loading. No training, no download, no new names. Blocks and strength are fixed by a rule on the velocity before any image.
- Zero strength must repeat the generic image. Labels are blind and published before the key.

| Outcome | Next |
|---|---|
| Own directions, one of the two windows: at least one more valid kind than the generic reference and than plain noise, on average and in 2 of 3 categories, at most one valid image fewer. The kinds must differ between semantic seeds | The transformer can choose by itself. Test new categories and prompts with conditions |
| Plain noise does as well | Take the simpler mechanism |
| Other pictures, same kinds | Variation is not selection. Go to rank 2 |
| Kinds change, but category or form breaks | The prototype carries the constraint too. Test a weaker strength once |

## Limits

- One training seed, one size, one form. The categories were used before.
- The author read the pairs, without the source of any answer. *Valid* is a judgment of names. No image was made.
- The linear map and the flows trained on some kinds that are held here. Only the restoration step is free of leakage. Overlap with the lists of the reserved categories was not checked.
- "Contradiction" is the only measure of explicit conditions, and few categories have one.

Files: [`results/krea2-restoration/`](../../results/krea2-restoration/) with `train.json`, answers, letters, key and `score.json`.
