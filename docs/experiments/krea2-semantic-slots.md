# Learned semantic slots: smallest experiment that can refute the idea

**Status: designed and implemented up to the image stage. Not run. Every stage needs its own approval by the project owner.** Design reasons, sources and cost basis: [`learned-slots.md`](../architecture/learned-slots.md).

## Question

Does a small module, trained on names from some categories, produce states of several valid kinds for a category that it never saw, from the generic prompt and a semantic seed alone?

**Idea under test:** learning *how to ask* the frozen models for a kind transfers between categories.

**Competing explanations of a success:** a stored list, a general disturbance, one new dominant kind, or kinds that come from the seed and not from the prompt.

## Stages

| Stage | Content | New images | GPU time (estimate) | Decides |
|---|---|---|---|---|
| A | Encode the word lists | 0 | 5 to 10 min | Can the measure tell real names apart at all? |
| B | Train four arms on states, apply the stop rule | 0 | 1 to 2 h | Does anything transfer to unseen categories? |
| C | Image panel, only after a pass or an undecided result | 128 | about 13 min | Do the states work in Turbo? |

A and B do not depend on Stage 0 and can run before, after or between its parts. They must not share the GPU with an image run. C can also run first, but its comparison with other methods needs the Stage 0 result.

No download and no new package is needed for A and B. Files: the Turbo weights in bfloat16 (only the text fusion is read), the FP8 text encoder and the tokenizer, all local. Outputs go to one folder.

## Arms

Plan: `experiments/semantic-slots.json`. All arms use 1 to 4 slots, 16 seed values, 2,000 steps of 8 categories and 32 seeds, and the assignment loss on fused states.

| Arm | Knows the category through | Purpose |
|---|---|---|
| `encoder-adapter` (**primary**) | Frozen encoder and adapter of rank 16 on the slot rows | The candidate |
| `encoder-adapter-half` | The same with 52 of 105 training categories | Does the number of categories limit transfer? |
| `encoder-inputs` | Frozen encoder only. The module never receives the category | Excludes a stored list for each category |
| `direct` | Its own weights only | Is the encoder's knowledge needed? |

Baselines without training, on the same states: `moved` (a difference between kind and category, copied from a training category), `gaussian` (sampled from the pooled covariance) and `dictionary` (names of the nearest training category).

Controls on every arm:

- **Wrong category:** the module reads another unseen category, and the names of the first are counted.
- **Seen categories:** 12 training categories, to detect a run that did not train.
- **Withheld names:** 20% of the names in training categories, never used in training or statistics.

If time is short, run `encoder-adapter` first. The other arms explain its result and are of little use without it, except `encoder-inputs`, which can pass alone.

## Stage A

```
python -m semantic_expansion.slots.train encode --weights <turbo.safetensors> --text-encoder <encoder.safetensors> --tokenizer <folder>
```

Each name is read after the 3 or 4 wordings of its category, and once after `a quiet library`.

**Gate.** The states read after `a quiet library` are matched to the states read after the category. At least 95% must find their own name, and the 95% limit of the margin must be at most 0.8. This limit is then the `margin` of the stop rule. If the gate fails, `train` and `evaluate` stop with an error before any training. Then the measure is unusable, and nothing follows about slots.

## Stage B

```
python -m semantic_expansion.slots.train train    --arm encoder-adapter <files>
python -m semantic_expansion.slots.train evaluate --arm encoder-adapter <files>          # development categories
python -m semantic_expansion.slots.train evaluate --arm encoder-adapter --final <files>  # unseen test categories, once
```

The checkpoint is chosen every 500 steps on the 12 development categories. Settings may change only on that evidence. `--final` reads the 12 near and 12 far categories once for each arm, after all settings are fixed.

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

A failure stops this arm before any image. The states of `gaussian` are the reference for "fits the category but matches no name", because such states gave no missing listed plant in 0 of 16 images ([name space](../results/krea2-name-space.md)). This stop rests on that analogy. It does not prove that the image model could not use the states.

### Reading

| Seen categories | Withheld names | Near | Far | Reading | Next step |
|---|---|---|---|---|---|
| Hit rate below 25% | any | no pass | no pass | Not trained. Optimization, ignored seed or too little capacity. No statement about transfer | One longer run with 8,000 steps (1 to 2 h), or one correction chosen on training loss and development categories |
| Hits | None | Fail | Fail | Only training names are reached: a stored list, or too few categories | Compare with the half-size arm. If the full arm is clearly better on development categories, more categories. Otherwise stop encoder slots |
| Hits | Hits | Fail | Fail | Fills gaps inside known categories only | Not a general mechanism. Stop, or limit the claim |
| Hits | any | Pass | Fail | Transfer inside known domains | Stage C on tropical plants only |
| Hits | any | Pass | Pass | Transfer at the level of states | Stage C |
| any | any | `encoder-inputs` passes | | The kinds come from the encoder, and no list is stored for a category | Prefer this arm |
| any | any | `direct` passes, encoder arms do not | | Differences repeat across categories | Drop the encoder arm |
| any | any | `moved` passes | | A copied difference is enough | Test `moved` in Stage C before any network |

Failures that the table cannot separate alone: a representation mismatch shows as a high loss on training names at all steps. Unsuitable wording shows as a difference between the wordings of one training category. Both can be read from the stored states without a new run.

## Stage C

Runs only the best passed arm. **The connection to the image runner is not built.** It is small, because the output is an ordinary block of added tokens at `taps`, and it is written after Stage B passes.

| | |
|---|---|
| Prompts | `tropical plants` and `a geological formation`. Neither is a training category. Training has other plants, and no landform |
| Forms | Unchanged; slots; slots of a wrong category (`a hat`); random directions with equal length per tap and token |
| Images | 2 prompts × 4 forms × 16 seeds = 128 on Turbo in its native configuration |
| Seeds | 2104 to 2119, registered as development. Semantic seeds from 1,000,000 |
| Positive reference | Real names through the same code path: earlier result 15 of 16. Before the panel, the path must reproduce these states exactly |

**New kind:** a kind, on or off the list, that no unchanged image of the prompt shows in these or earlier seeds. A kind whose name is in the training words is a memorized mapping and has its own row. It does not count. Labels are blind and follow [visual-labeling.md](../visual-labeling.md), at both label levels.

**Pass, for each prompt:** more pairs with a new kind than the wrong-category form **and** than the random form (one-sided exact McNemar over seeds, 5% each), at least 3 different new kinds, at most 3 of 16 images with a hybrid or bad quality, and at most 1 more image that leaves the category than in the unchanged form.

- If 50% of the slot images and none of the control images show a new kind, one comparison passes with probability 0.96. At 40% it is 0.84, and at 30% only 0.55. If the controls reach 10%, 50% passes with 0.67. A missed limit is therefore reported with counts and not as an absent effect.
- Always report separately: missing listed kinds, valid unlisted kinds, the dominant kind, hybrids, quality and scene. The dominant kind may stay.
- One new kind in most images is a new default and not coverage.

| States | Images | Reading |
|---|---|---|
| Pass | Pass | First evidence for a name-free mechanism, development level. Then explicit constraints, a confirmatory run on new seeds, Raw, and one use of the held-out hierarchies |
| Pass | Fail, with the right category | The states resemble names but miss what the image model needs. Next: supervision through the image model with one fixed target per seed |
| Pass | Fail, also for real names through the same path | Error in the path |
| Undecided | Pass | The word lists were too short for the measure |

Explicit constraints, such as `tropical plants in red pots on the left`, are tested only after a pass, with real name tokens as reference. No earlier test covers them, so the contract's third condition before adapter training is only partly met. Stages A and B do not touch image generation. The project owner decides whether they may start before this condition is met.

## Limits fixed in advance

- A pass in Stage B is a result about encoder states. It is no evidence about images.
- 12 categories per group detect a broad effect. An effect in a quarter of the categories is likely to be missed.
- The lists hold 7 to 20 names for each category. A valid name outside the list counts as unlisted, so hit rates are lower limits.
- All states come from the FP8 encoder and the fusion of Turbo.
- A module can also learn a kind that Krea 2 cannot draw. Only Stage C shows this.
- Do not read `far` and `near` after a change of settings. New test categories are then needed.
