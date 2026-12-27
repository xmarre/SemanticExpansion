# Learned semantic slots: smallest experiment that can refute the idea

**Status: Stage A and Stage B1 are complete (2026-12-24). The module learned its training names and did not transfer. B2 and C are not approved and not recommended in this form.** The word lists, split, settings and thresholds were fixed before the first run. Results and next step: [`krea2-semantic-slots.md`](../results/krea2-semantic-slots.md). Design reasons, sources and cost basis: [`learned-slots.md`](../architecture/learned-slots.md).

## Question

Does a small module, trained on names from some categories, produce states of several valid kinds for a category that it never saw, from the generic prompt and a semantic seed alone?

**Idea under test:** learning *how to ask* the frozen models for a kind transfers between categories.

**Competing explanations of a success:** a stored list, a general disturbance, one new dominant kind, or kinds that come from the seed and not from the prompt.

## Stages

| Stage | Content | New images | Time (estimate) | Decides |
|---|---|---|---|---|
| A | Encode the word lists, store tap statistics, read the baselines without training | 0 | 8 to 14 min | Can the measure tell real names apart at all? Is a copied difference enough? |
| B1 | Train `encoder-adapter` alone, apply the stop rule | 0 | 22 to 45 min | Does anything transfer to unseen categories? |
| B2 | The other three arms, only if B1 learned its training categories | 0 | 45 to 100 min | Why does B1 pass or fail? |
| C | Image panel, only after a pass | 192 | about 20 min | Do the states work in Turbo, and better than a phrase? |

**The first part is A and B1: 30 to 60 min.** It is complete in itself. B2 only explains its result. Measured: A took 7 min, and B1 took 61 min with both evaluations. Each command writes the time that is left to `progress.txt`. `train` stops by itself after 100 steps if it would take longer than `--limit-minutes`.

A and B do not depend on Stage 0 and can run before, after or between its parts. They must not share the GPU with an image run. C can also run before Stage 0, but its comparison with other methods needs the Stage 0 result.

No download and no new package is needed for A and B. Files: the Turbo weights in bfloat16 (only the text fusion is read), the FP8 text encoder and the tokenizer, all local. Outputs go to one folder (`--out`). The hash cache goes to `runs/` in the checkout.

## Word lists

138 categories with 1,796 names, after an [audit](slot-inventory-audit.md) for wrong membership, synonyms, ambiguity and overlap. 102 categories train, 12 choose the checkpoint, and 24 are unseen: 12 from the same domains (near) and 12 from music, sport and maritime (far). A category whose members can also belong to another category always trains.

## Arms

Plan: `experiments/semantic-slots.json`. All arms use 1 to 4 slots, 16 seed values, 2,000 steps of 8 categories and 32 seeds, and the assignment loss on fused states.

| Arm | Knows the category through | Purpose |
|---|---|---|
| `encoder-adapter` (**primary**) | Frozen encoder and adapter of rank 16 on the slot rows | The candidate |
| `encoder-adapter-half` | The same with 51 of 102 training categories | Does the number of categories limit transfer? |
| `encoder-inputs` | Frozen encoder only. The module never receives the category | Excludes a stored list for each category. The same start, seed and rate as the primary arm, so the adapter is the only difference |
| `direct` | Its own weights only | Is the encoder's knowledge needed? |

Baselines without training, on the same states: `moved` (a difference between kind and category, copied from a training category), `gaussian` (sampled from the pooled covariance) and `dictionary` (names of the nearest training category).

Controls on every arm:

- **Wrong category:** the module reads another unseen category, and the names of the first are counted.
- **Seen categories:** 12 training categories, to detect a run that did not train.
- **Withheld names:** 20% of the names in training categories, never used in training or statistics.

### Order of the arms

`encoder-adapter` runs alone first, with its final evaluation. The other arms run only if it **trained**: a hit rate of at least 25% on the seen categories. The commands enforce this order.

- **All settings of all arms are fixed before the first `--final`.** That command stores them. A later change of any arm is refused, and so is a second reading of the unseen categories by the same arm.
- **An arm that did not train does not read the unseen categories.** Its result there would say nothing about transfer, and a corrected run needs them unread.
- **If the primary arm did not train, no other arm runs.** Stop and report. A longer or corrected run needs its own approval.
- **`encoder-inputs` is no exception.** It is the primary arm with the adapter fixed at zero. If the larger form cannot reach even its training names, a pass of the smaller one is unlikely, and its failure would add nothing. One pattern changes this: a training loss that first falls and then rises, or that becomes unstable. Then the adapter is the suspect, and `encoder-inputs` is a sensible correction to propose.
- **If the primary arm trained and failed on unseen categories, `encoder-inputs` is worth running.** It cannot store a list for each category, so it can pass where the primary arm learned the list.

## Stage A

```
python -m semantic_expansion.slots.train files  <files>    # hashes of the model files, again after the last command
python -m semantic_expansion.slots.train encode --weights <turbo.safetensors> --text-encoder <encoder.safetensors> --tokenizer <folder>
```

The command also writes `run.json` with the hashes of the files. Each name is read after the 3 or 4 wordings of its category, and once after `a quiet library`.

**Gate.** The states read after `a quiet library` are matched to the states read after the category. At least 95% must find their own name, and the 95% limit of the margin must be at most 0.8. This limit is then the `margin` of the stop rule. If the gate fails, `train` and `evaluate` stop with an error before any training. Then the measure is unusable, and nothing follows about slots.

**Baselines before training.** `moved`, `gaussian` and `dictionary` are read on the 12 development categories (`baselines.dev.json`). They need no trained arm. If `moved` passes, `train` refuses to start: a copied difference may be enough, and it is examined first.

**Tap statistics.** The same pass stores what the [interface note](../architecture/injected-conditioning.md) lists as not measured: mean, deviation, length and covariance spectrum for each of the 12 taps. Token roles are kept apart: category tokens, name tokens and each of the 5 closing template tokens. Only training categories and names that are not withheld enter. `tap-statistics.pt` has about 3 MB, and `tap-statistics.json` holds a short table. No arm uses these values. The words repeat over wordings, so the number of rows is larger than the number of independent states, above all for the closing tokens. The difference between the FP8 and the full-precision encoder is not measured, because the second file is not available locally.

## Gradient check

```
python -m semantic_expansion.slots.train check <files>
```

It runs on the real encoder and the real training batches. `train` starts only if every rule holds:

| Check | Rule |
|---|---|
| Real token vectors of names in the place of the slots | At least 95% are read as their own name |
| Three real batches with updates | All gradients finite. Slot inputs, and after the first update both adapter factors, get a gradient. The first factor has none in the first step, because the second starts at zero |
| Frozen weights | No gradient, and an equal hash before and after |
| Derivative | On a float32 copy, finite differences along the gradient agree within 5% for two neighboring step sizes |
| Rounding | The bfloat16 gradient has a cosine of at least 0.8 with the float32 gradient |

It also records the time and the peak memory of each batch, the length of the slot inputs next to real token vectors, and the effect of one update at smaller rates. The last two are not rules.

**Changed after the first try.** The first version used five step sizes down to 1e-5 of the parameter length and asked for one that agrees. The slot inputs failed (closest ratio 0.28), and both adapter factors passed. In the tiny test model the same pattern came from step sizes that are too large for a strongly curved loss. The check now goes down to 1e-7 and asks for two neighboring sizes. The tolerance is the same. No arm was trained in between. The encoder file stays FP8. Both the run and this check expand it to bfloat16 in memory, as all earlier runs did.

## Stage B

```
python -m semantic_expansion.slots.train train    --arm encoder-adapter <files>
python -m semantic_expansion.slots.train evaluate --arm encoder-adapter <files>          # development categories
python -m semantic_expansion.slots.train evaluate --arm encoder-adapter --final <files>  # unseen test categories, once
```

**Time.** The project owner allowed one run with 90 minutes in total for training and both evaluations. Training gets at most 75 min (`--limit-minutes 75`), and the rest is for the evaluations. `encoder-adapter.times.json` lists loading, training, checks, saving and evaluation apart.

**Interruption.** Every 100 steps, `train` saves module, optimizer, step and random state to `encoder-adapter.resume.pt`. `--resume` continues from there. On a CPU with tiny models, the resumed run is bit-identical to an uninterrupted one. On the GPU this is not tested. Saving changes no result.

**What the module adds.** Both evaluations also read the module with its adapter switched off, and the module before training (`parts`). These values describe the result and do not enter a verdict. The adapter and the input vectors were trained together, so the first form does not replace the arm `encoder-inputs`.

The checkpoint is chosen every 500 steps on the 12 development categories. Settings may change only on that evidence, and only before the first `--final`. `--final` reads the 12 near and 12 far categories once for each arm.

### Measure

64 semantic seeds for each category. Names with the same token count are compared, training names included.

- **Hit:** the nearest name belongs to the category of the prompt, and its distance is at most `margin` times the distance of the second nearest name.
- **Unlisted:** the nearest name belongs to the category, there is no hit, and the state lies as far from the category centre as real names do (0.7 to 1.4 times their median). It can be a valid kind that the list lacks, or no kind.

Closeness alone is not used, because an average is closer to the names than another real name is.

### Stop rule

Near and far categories are judged separately. The category is the unit, 12 each.

| Verdict | Condition |
|---|---|
| **Pass** | Mean hit rate at least 25%, at least 3 different names in the median category, and more hits than with the wrong category (one-sided sign test over categories, 5%) |
| **Undecided** | No pass, and the unlisted share is at least 20 points above the `gaussian` baseline |
| **Fail** | Otherwise |

**"Undecided" does not open Stage C.** The baseline analysis showed, before any module was evaluated, that the unlisted share does not separate valid kinds from random states around the category centre ([result](../results/krea2-semantic-slots.md)).

A failure stops this arm before any image. The states of `gaussian` are the reference for "fits the category but matches no name", because such states gave no missing listed plant in 0 of 16 images ([name space](../results/krea2-name-space.md)). This stop rests on that analogy. It does not prove that the image model could not use the states.

### Four separate properties

The verdict uses hits. The report also gives four properties for the slots, the baselines and real names in another context:

| Property | Value |
|---|---|
| Specificity | Share of states that are nearer to one name than to the average of the category |
| Compatibility | Share of states whose nearest name belongs to the category. The wrong-category control shows how much of this comes from the prompt |
| Diversity | Number and effective number of nearest names, share of the most frequent one, and the distance between seeds relative to the distance between real names |
| Similarity | Median distance to the nearest name |

**None of them shows that the image model receives the identity.** A state can be near a name and still fail in an image. Only Stage C tests this.

### Reading a failure

| Explanation | Evidence in this run | Limit |
|---|---|---|
| Optimization failure | Training loss does not come below the loss of the category average, or is still falling at the end. Seen hit rate below 25% | Does not separate too few steps from too little capacity |
| Representation mismatch | Low loss, but the taps of the slot rows lie outside the range of real names. Or real token vectors fail in the gradient check | The loss sees only the fused state. The effect on images stays open |
| Diversity collapse | Few effective names and a small distance between seeds, on seen categories too | |
| No transfer | Hits on seen categories, none on unseen ones | Cannot be separated from the next row |
| Insufficient supervision | Withheld names in seen categories are reached less than training names, unseen categories not at all | Needs the arm with half of the categories |

`loss_references` holds three loss values for comparison: the category average, another real name, and the same name after another wording.

### Reading

| Seen categories | Withheld names | Near | Far | Reading | Next step |
|---|---|---|---|---|---|
| Hit rate below 25% | any | not read | not read | Not trained. Optimization, ignored seed or too little capacity. No statement about transfer | Stop and report. Possible proposals, each with its own approval: one longer run with 8,000 steps (1 to 2 h), or one correction chosen on training loss and development categories |
| Hits | None | Fail | Fail | Only training names are reached: a stored list, or too few categories | Run the other arms. Compare with the half-size arm. If the full arm is clearly better on development categories, more categories. Otherwise stop encoder slots |
| Hits | Hits | Fail | Fail | Fills gaps inside known categories only | Not a general mechanism. Stop, or limit the claim |
| Hits | any | Pass | Fail | Transfer inside known domains | Stage C on tropical plants only |
| Hits | any | Pass | Pass | Transfer at the level of states | Stage C |
| Hits | any | `encoder-inputs` passes | | The kinds come from the encoder, and no list is stored for a category | Prefer this arm |
| Hits | any | `direct` passes, encoder arms do not | | Differences repeat across categories | Drop the encoder arm |
| any | any | `moved` passes | | A copied difference is enough | Test `moved` in Stage C before any network |

Failures that the table cannot separate alone: a representation mismatch shows as a high loss on training names at all steps. Unsuitable wording shows as a difference between the wordings of one training category. Both can be read from the stored states without a new run.

## Stage C

Runs only the best passed arm. **The connection to the image runner is not built.** It is small, because the output is an ordinary block of added tokens at `taps`, and it is written after Stage B passes.

| | |
|---|---|
| Prompts | `tropical plants` and `a geological formation`. Neither is a training category. Training has other plants, and no landform |
| Forms | Unchanged; slots; slots of a wrong category (`a hat`); random directions with equal length per tap and token; phrase (`<prompt>, an uncommon kind`); neutral phrase (`<prompt>, a nice picture`) |
| Images | 2 prompts × 6 forms × 16 seeds = 192 on Turbo in its native configuration |
| Seeds | 2104 to 2119, registered as development. Semantic seeds from 1,000,000 |
| Positive reference | Real names through the same code path: earlier result 15 of 16. Before the panel, the path must reproduce these states exactly |

**New kind:** a kind, on or off the list, that no unchanged image of the prompt shows in these or earlier seeds. A kind whose name is in the training words is a memorized mapping and has its own row. It does not count. Labels are blind and follow [visual-labeling.md](../visual-labeling.md), at both label levels.

**Pass, for each prompt:** more pairs with a new kind than the wrong-category form **and** than the random form (one-sided exact McNemar over seeds, 5% each), at least 3 different new kinds, at most 3 of 16 images with a hybrid or bad quality, and at most 1 more image that leaves the category than in the unchanged form.

**The phrase is a baseline that the module must beat.** It names no kind and has the same token count as the neutral phrase (3 tokens and the comma). Both texts are fixed here. If the slots pass but do not show more pairs with a new kind than the phrase (same test, 5%), they work, but a fixed text does as much. Then nothing larger is trained. The phrase itself counts as effective only against the neutral phrase.

- If 50% of the slot images and none of the control images show a new kind, one comparison passes with probability 0.96. At 40% it is 0.84, and at 30% only 0.55. If the controls reach 10%, 50% passes with 0.67. A missed limit is therefore reported with counts and not as an absent effect.
- Always report separately: missing listed kinds, valid unlisted kinds, the dominant kind, hybrids, quality and scene. The dominant kind may stay.
- One new kind in most images is a new default and not coverage.

| States | Images | Reading |
|---|---|---|
| Pass | Pass | First evidence for a name-free mechanism, development level. Then explicit constraints, a confirmatory run on new seeds, Raw, and one use of the held-out hierarchies |
| Pass | Fail, with the right category | The states resemble names but miss what the image model needs. Next: supervision through the image model with one fixed target per seed |
| Pass | Fail, also for real names through the same path | Error in the path |

## What must hold before and after

The [gates for learned modules](../research-contracts.md#gates-for-learned-modules) treat this experiment as a small feasibility test.

| Requirement | State |
|---|---|
| A measured gap that exceeds judge error | Met: [gap check](../results/krea2-gap-check.md) |
| A sufficiency result with controls at the place of the module | Met: [added tokens](../results/krea2-added-tokens.md), 15 of 16 |
| A frozen plan with an exit rule | This document and `experiments/semantic-slots.json` |
| **Approval of the run** | Given for A and B1 on 2026-12-24. **Open for B2 and C** |

Kept context and quality is an **exit condition**, because it can only be measured on the module. Stage C covers quality and the category. Explicit constraints, such as `tropical plants in red pots on the left`, are tested after a pass in images, with real name tokens as reference. No earlier test covers them. Until then, larger training and any claim that the module works are excluded.

### Tests that are not a condition for A and B

| Test | Why it does not decide about A and B | Where it belongs |
|---|---|---|
| Phrase without a name | The arms are trained on states of real names and do not build on the phrase. If the phrase works, a module must still show more. If it fails, only this wording fails. A strong effect in several categories would favor `encoder-inputs`, which changes the order of the arms and not the need for them | Stage C, as baseline. It can also run earlier |
| Only early or only late taps of a name | It would show which taps the image model needs. The loss already compares what the image model reads from all taps | Diagnostic, if `encoder-inputs` fails or states pass and images fail |

## Limits fixed in advance

- A pass in Stage B is a result about encoder states. It is no evidence about images.
- 12 categories per group detect a broad effect. An effect in a quarter of the categories is likely to be missed.
- The lists hold 7 to 20 names for each category. A valid name outside the list counts as unlisted, so hit rates are lower limits.
- All states come from the FP8 encoder and the fusion of Turbo.
- A module can also learn a kind that Krea 2 cannot draw. Only Stage C shows this.
- All arms use one initialization and one training seed. A small difference between two arms is not evidence.
- Do not read `far` and `near` after a change of settings. New test categories are then needed.
