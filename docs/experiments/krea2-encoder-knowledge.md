# Does Krea 2's frozen text encoder supply several kinds for a generic prompt?

**Status: built and tested on a tiny random model. Not run on Qwen3-VL, and the run is not approved.** The prompts, limits and readings below are fixed before the run.

## Why

The [first learned slots](../results/krea2-semantic-slots.md) stored the names of their training categories and gave no kinds for new ones. The design assumes that the frozen encoder can supply kinds of an unseen category, and that a module only has to ask for them. This assumption was never measured. If it is wrong, more slot training in this encoder is pointless.

No training, no images, no download. The command reads only the text encoder file and the tokenizer.

## Measurement

The encoder is a [complete language model](../architecture/frozen-text-encoder.md). The command continues each prompt with it.

| Form | Text | Purpose |
|---|---|---|
| `cue` (**decides**) | Krea 2's template, then `<prompt>, for example` | A request without a kind, at the place of the slots |
| `place` | Krea 2's template, then `<prompt>,` | What comes at that place without a request |
| `answer` | Chat question for one member of the category | A direct request, outside Krea 2's template |
| `list` | Chat request for 20 members, most likely token each time | What the model knows, apart from how it chooses |

- 64 draws for each prompt at temperature 1, up to 12 tokens. No draw is filtered.
- Only the first phrase counts. A hit is a listed name inside it. The other category in the control is the next one in the list.
- **`dev`:** the 12 development categories. They decide.
- **`train`:** 102 more categories as a repetition. Nothing is fitted, so they are valid here. Categories in this group can overlap, so the control is less strict.
- **`target`:** `tropical plants` and `a geological formation`, read with the concept lists of the image tests. Two prompts give a description and no verdict.
- The 24 test categories of the slots and all held-out hierarchies are not read.

```
python -m semantic_expansion.slots.knowledge --text-encoder <encoder.safetensors> --tokenizer <folder> --out <folder>
```

Estimate: 4 to 8 minutes on the local GPU, below 15 GB. `progress.txt` shows the state, and `knowledge.json` holds all counts and all unlisted answers. The file hash is taken before and after.

## Rules

**Pass of a form:** the limits of the slot experiment. Mean hit rate at least 25%, at least 3 different listed names in the median category, and more hits than for the names of another category (one-sided sign test over 12 categories, 5%).

**Narrow:** in the median category, one phrase takes more than half of the draws.

**Known:** the list has at least 5 listed names in the median category.

| Outcome on `dev` | Reading | Consequence |
|---|---|---|
| `cue` passes and is not narrow | The encoder makes a varied choice at the place of the slots after a fixed text | The knowledge and the choice are there. Train slots on the encoder's own answers for many more categories, or on its next-token distribution. Compare with the fixed cue text as baseline |
| `cue` fails or is narrow, but `answer` passes or the names are known | Kinds are known, and the choice is narrow or needs a stronger request | A module has to add the choice. The names that the list gives beyond the draws show how much is missing |
| Nothing passes and the names are not known | No evidence that the encoder supplies kinds | First read the unlisted answers. If they are no valid kinds either, close encoder slots |

`place` has no consequence of its own. If it passes, the request is not needed.

## Limits

- **Listed names give a lower limit.** The lists hold 7 to 20 names for each category. Unlisted answers are stored and must be read before a negative conclusion. A reading by a language model is marked as such.
- **A sampled name is prompt expansion**, even if it stays inside the encoder. This run measures the supply of kinds and tests no mechanism.
- A name from the encoder can be one that Krea 2 cannot draw.
- A pass does not show that learned vectors can trigger the same choice. It shows that a text can.
- The FP8 file is expanded to bfloat16. The effect of this rounding on next-token probabilities is not measured.
- `cue` and `answer` are one wording each. A failure rejects that wording only, and this is why the list is read too.
