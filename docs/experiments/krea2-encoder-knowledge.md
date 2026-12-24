# Which kinds does Krea 2's frozen text encoder know, and can Krea 2 reach them?

**Status: complete (2026-12-24). [Result](../results/krea2-encoder-knowledge.md).** Prompts, categories, metrics, limits and readings below were fixed before the run. No training, no images, no download.

## Why

The [first learned slots](../results/krea2-semantic-slots.md) stored the names of their training categories. For new categories they gave the category and no kind. The design assumes that the frozen encoder can supply kinds of an unseen category. This was never measured. The encoder is a [complete language model](../architecture/frozen-text-encoder.md), so it can be asked directly.

The run separates three questions: does the encoder **know** the kinds, can it **choose** among them under Krea 2's conditioning, and is the choice **present in the layers** that Krea 2 reads?

## Conditions

`P` is the generic prompt. *Before* means inside the user turn, before the closing template tokens. This is where the slots and all working added names stand. *After* means after the assistant header.

| Condition | System text | Text | Position |
|---|---|---|---|
| `krea-place` | Krea 2 | `P,` | before |
| `krea-cue` (**main**) | Krea 2 | `P, for example` | before |
| `krea-cue-specifically` | Krea 2 | `P, specifically` | before |
| `krea-cue-photo`, `krea-cue-light` | Krea 2 | `a photo of P, for example`; `P in soft morning light, for example` | before |
| `krea-header` | Krea 2 | `P` | after |
| `krea-ask` | Krea 2 | Instruction to name one member | after |
| `chat-cue` | none | `P, for example` | before |
| `chat-ask`, `chat-ask-other` | none | The instruction in two wordings | after |

| Comparison | Isolates |
|---|---|
| `chat-cue` with `krea-cue` | Krea 2's system text |
| `chat-ask` with `krea-ask` | The same, with an instruction |
| `krea-ask` with `krea-cue` | Instruction and position together |
| `krea-place` with `krea-cue` | The request |
| `krea-cue` with its three variants | Wording and context |

- 128 draws for each prompt at temperature 1, up to 12 tokens. No candidate list, no filter. An answer is the complete first phrase, so names of several tokens count as a whole.
- `krea-header` gives a description. 40 tokens are read, and only the first listed name in it counts. Its value is a lower limit.
- **List:** the most likely answer to a request for 20 members. It shows knowledge apart from the choice.
- **Positive control:** the model is asked for each listed name, and for each name of another category, whether it is a member.

## Categories

| Group | Prompts | Role |
|---|---|---|
| `dev` | The 12 development categories of the slot experiment | **Decides** |
| `target` | `tropical plants`, `a geological formation` | Description. These are the prompts of the image tests |
| `train` | 102 training categories, for `krea-cue` and `chat-ask` | Repetition with listed names only, as far as the time allows. Nothing is fitted here |

Held-out hierarchies are not asked. The 24 test categories of the slots are used only in the check of the representation measure, where their states were read before.

## Open vocabulary

The word lists are a reference and not the permitted vocabulary. Every different answer outside them gets one label:

| Label | Meaning |
|---|---|
| `valid` | A specific member of the category. The label also gives the **identity**, which joins spellings, plurals and synonyms |
| `general` | The category itself, a broader group, or a description without a specific kind |
| `wrong` | Not a member, or no name |
| `unclear` | Ambiguous, or not known to the labeler. It never counts as valid |

- **Taxonomic levels:** a label can name a broader identity (`king cobra` within `cobra`). If both occur, they count once.
- A label can also reject an accidental match with the list.
- The table for labeling shows category and answer in random order, without condition and frequency. The labels are committed before they are joined with the counts.
- **Set with the labels, after the run and before any count was read:** an empty answer is wrong, and so is every answer that the [label file](../../results/krea2-encoder-knowledge/labels.txt) does not name. Its first lines give the further conventions, for example for alternatives in one answer.
- A language model writes the labels, and no person checks them. All results are therefore reported twice: with listed names only (lower limit), and with labels.

## Metrics

| Question | Metric |
|---|---|
| Valid kinds | Share of valid answers; number of different identities; identities outside the lists |
| Concentration | Share of the dominant identity; probability that two draws agree (`collision`, no bias from the number of draws) |
| Effective diversity | Exponential of the entropy over identities |
| Lexical variation | The same value over phrases. The difference to identities is variation of words only |
| Seeds | Agreement of the identity distributions of draws 1 to 64 and 65 to 128. It is the noise level for the next row |
| Wording and context | Agreement of the identity distributions between `krea-cue` and every other condition |
| Invalid answers | Shares of `general`, `wrong` and `unclear` |
| Category | Listed names of the right category against listed names of another one |

## States

1. **Layers.** At the position where a name starts, each of the 12 taps is read through the final norm and the output matrix. The values are the agreement with the final next-token distribution, and the probability on first tokens of own and of other listed names. A low value at a tap does not prove absence, because the fusion can read it in another way.
2. **Chosen names against working states.** Each name that `krea-cue` chose is read after the cue and in the form that works in images (`P, <name>`). A name is recognized if the second state is clearly nearer than any other listed name, with the limit of the slot experiment. By causality, the states of a sampled name equal those of the same text in a prompt, so this measures only the effect of the cue.
3. **Check of the representation measure.** Each real name of the 36 categories that did not train is read as if the lists lacked it. If such names look like the states of the trained module, the earlier measure could not have noticed valid kinds outside the lists.
4. **Training loss of a valid kind outside the targets.** The loss of the slot experiment for withheld real names, against the category average and the targets.

**None of this shows that the image model receives an identity.** That needs images.

## Decision rules

- **Pass** of a condition on `dev`: at least 25% valid answers on average, at least 3 identities in the median category, and more hits in the lists of the right category than of another one (one-sided sign test over 12 categories, 5%).
- **Narrow:** the dominant identity takes more than half of the valid answers in the median category.
- **Known:** the list gives at least 5 valid names in the median category.
- **Recognized** (positive control): at least 80% of listed names accepted and 80% of other names rejected.

| Outcome, first match | Reading | Next step |
|---|---|---|
| `krea-place` passes and is not narrow | Access is open without a request | The missing part is only the use of the choice. Test the encoder's own distribution as a training target |
| `krea-cue` passes and is not narrow | Access is open after a fixed request | The same, and slots have to learn the request. The cue text is the baseline |
| `krea-cue` passes and is narrow | One dominant kind | A module must widen the choice |
| `krea-ask` passes and is not narrow | Open only after the header with an instruction | Study the position and the interface first |
| `chat-cue` passes and is not narrow | Krea 2's system text closes the access | Study the template first |
| Only an instruction outside the template, or the list, works | Known, not accessible at the place of the slots | Interface before any training |
| Nothing works, control recognized | Recognized but not produced | Other positive controls before a conclusion |
| Nothing works, control failed | Undecided | The instrument is not valid |

The outcome does not start training and does not make sampled names a method. A sampled name is [prompt expansion](../architecture/frozen-text-encoder.md#when-is-it-prompt-expansion), even if it stays inside the encoder.

## Run

```
python -m semantic_expansion.slots.knowledge measure --text-encoder <encoder.safetensors> --tokenizer <folder> --weights <turbo.safetensors> --slots <folder of the slot run> --minutes 7 --out <folder>
python -m semantic_expansion.slots.knowledge judge --labels <labels.jsonl> --out <folder>
```

Estimate before the run: 5 to 8 minutes, below 20 GB. Measured: 11.7 minutes, and the repetition did not start. The deciding parts run first. The repetition starts no further category after 7 minutes. The folder of the slot run is only read. The hashes of both model files are taken before and after.

## Left out

| Item | Reason |
|---|---|
| Full-precision encoder | The file is not available locally. The effect of FP8 on the probabilities stays unknown |
| Exact probability of every name | 128 draws estimate the same distribution with complete names. A share below about 2% is not resolved |
| Other temperatures | They change the distribution of the model. The question is its own distribution |
| Labels for the repetition and for `krea-header` | The number of answers. Both report listed names only |
| Learned vectors that trigger the choice | Needs training |

## Limits

- 12 categories decide. Each request form has one to four wordings, and a failure rejects those wordings only.
- A pass shows that a text can trigger the choice. It does not show that learned vectors can.
- The encoder can name kinds that Krea 2 cannot draw.
