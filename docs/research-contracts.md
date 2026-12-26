# Research contracts

These rules make results from separate experiments comparable. The machine-readable part is in `semantic_expansion/schemas/`. `python -m semantic_expansion.records` validates files against it.

## Records

| Record | File | Purpose |
|---|---|---|
| `concept_hierarchy` | `concepts/<hierarchy_id>.json` | Generic category and its checkable concepts |
| `prompt` | `<run>/prompts.jsonl` | Prompt text, condition and non-category constraints |
| `run_manifest` | `<run>/manifest.json` | Model files, settings, runtime, seeds |
| `image` | `<run>/images.jsonl` | One line per requested sample, failures included |
| `intervention` | `<run>/intervention.json` | Internal change, its site, claim and controls |
| `judgment` | `<run>/judgments/<judge_id>.jsonl` | Verdicts, one dimension at a time |
| `visual_label` | `results/<experiment>/visual_labels.jsonl` | Label levels per image, by [visual-labeling.md](visual-labeling.md) |
| `calibration` | `calibration/<judge_id>/<hierarchy_id>.json` | Judge error on images with known labels |
| `measurement` | `results/<experiment_id>.json` | Reported numbers |

Run directories go under `runs/`, which Git ignores. Commit the manifest, prompts, image records, judgments and measurements of a reported experiment under `results/<experiment_id>/`. Do not commit weights, papers or bulk images.

Records reject unknown fields. Use `extra` for fields of one experiment. A field that a second experiment needs goes into the schema.

Rules that the schema cannot express:

- Guidance scales differ between implementations. Krea's code computes `cond + g*(cond - uncond)`, ComfyUI computes `uncond + s*(cond - uncond)`, and `s = 1 + g`. Record the passed value, its convention and `standard_cfg_scale`.
- An expanded prompt is frozen as data before generation, with its source and every listed concept that it names. Use the `seeds` field when the text differs per seed.
- Methods that couple the samples of a batch, such as contextual repulsion, make those images dependent. Resample batches for intervals, and compare methods at equal batch size.
- Record failed samples with `status: failed`. They stay in the denominator.

## Contract version

The shared rules have a version, now 2.11. It covers the evaluation protocol, the visual label rules, these contracts, the concept lists, the schemas, the seed registry and the donor families. `semantic_expansion/contracts/manifest.json` holds their hashes.

Every new experiment plan has an `evaluation` block:

```json
{
  "contract": "2.11",
  "experiment": "krea2-stage-0",
  "purpose": "calibration",
  "hierarchies": ["tropical-plants"],
  "image_seeds": [2100, 2101, 2102, 2103],
  "donors": {"tropical-plants": ["tropical-plants.cacao"]},
  "fit_names": []
}
```

- The runner calls `contract.check_files()` and `contract.check_plan(plan["evaluation"])` before it loads a model. The command `python -m semantic_expansion.contract plan <file>` does the same.
- The check stops when the plan is newer than the contract of the branch or has another major version, a shared file differs from the manifest, a seed is not registered for this purpose, a donor has no family, or a fitted name belongs to a withheld, validation or held-out concept.
- A runner that does not call the check is not protected. A branch without `semantic_expansion/contract.py` holds an older contract and must take the current one from its base before it runs or labels anything new.
- Change shared files only on the branch that owns them. Each change gets a new version number and a new manifest (`python -m semantic_expansion.contract write-manifest`). Other branches take the files unchanged. The minor number rises when the change only adds seeds, updates their state, adds families or checks, or clears up a text, and older plans of the same major version stay valid. The major number rises when a rule changes the meaning of a plan or a count.
- A new experiment id in the seed registry or a new family is such a change too.

## Code layout

| Path | Content |
|---|---|
| `semantic_expansion/records.py`, `schemas/` | Shared records |
| `semantic_expansion/contract.py`, `contracts/` | Contract version, seed registry, donor families and plan check |
| `semantic_expansion/judge/`, `metrics.py` | Judge, calibration and coverage statistics |
| `semantic_expansion/backends/` | Model-specific generation code |
| `semantic_expansion/interventions/` | Internal interventions |
| `docs/evaluation-protocol.md` | Dimensions, statistics and acceptance rules |
| `concepts/`, `calibration/` | Hierarchies and measured judge error |
| `docs/literature/`, `docs/architecture/` | Literature findings and source-code facts |

## Evidence classes

Every document labels a statement as one of these:

- **Literature**: a published claim, with a citation. State whether the paper tested it on this model family.
- **Source fact**: read in code or a checkpoint, with a repository, commit and line.
- **Hypothesis**: not yet tested. State the observation that would refute it.
- **Empirical result**: measured here, with run ids, sample size and interval.

Output of synthetic tests shows that code is correct. It is not evidence about a model.

## Causal claims

| Claim | Question | Minimum design |
|---|---|---|
| `sufficiency` | Can a change at this site produce the concept? | Put donor states into a generic run. Compare with an identity swap, an unrelated donor and a generic-paraphrase donor. |
| `necessity` | Does the concept need this site? | Remove or replace the states in a run that normally shows the concept. Compare with a norm-matched random change at the same site. |
| `natural_flow` | Does the unchanged model use this site to select the concept? | Measure unmodified generic runs and predict their outcome from the states at the site. An intervention alone cannot answer this. |
| `mechanism_performance` | Does a proposed mechanism widen coverage? | Compare with the unchanged model and an equal-sample expanded-prompt baseline. |

Interpretation limits:

- A successful named-concept swap shows sufficiency. It does not show that the generic representation lacks the concept, or that the site is the original bottleneck.
- Failure after ablation does not localize the concept. Damage to general function gives the same result, so check image quality and unrelated concepts.
- For a fixed prompt, the encoder output and the fused text are constant across diffusion seeds, up to the input of the first transformer block. Differences between seeds then come from noise that interacts with this constant state, so states before block 0 cannot predict them. From the output of block 0 on, text tokens have attended to the noisy image and can differ between seeds. Test natural flow there.
- A constant conditioning state can still give a multimodal image distribution, and a deterministic change can move probability between its modes. Test deterministic and stochastic interventions separately. Per-sample semantic randomness is a hypothesis, not a requirement.

Facts about the Krea 2 text path that constrain the controls (source and commits: `docs/architecture/krea2-conditioning.md`):

- The text encoder is causal. In `tropical plants, monstera`, the states of the `tropical plants` tokens equal those of the generic prompt. A swap of that span from that donor is an identity swap, not a failed treatment. A category-span donor must put the name before the category.
- After the encoder, text tokens have no order. Token positions matter only inside the encoder. Token count and mask still matter after it.
- `same_prompt_donor` uses the same prompt with another seed, and separates the donor concept from the donor layout. `full_state_replacement` is a positive control: replacing all text rows and the mask before block 0 must reproduce the donor-prompt image. If it does not, the tooling is wrong.

Each intervention declares whether token count, attention mask, token positions, layer stack, context words and model state are matched. `differs` is allowed, but the text of the result must name it as a possible explanation.

## Raw and Turbo

- Each variant runs with its own documented configuration. Set `native_config` to true only when all settings match, and cite the source in `justification`.
- Compare each variant's distribution with its own explicit-prompt reference. A direct Raw–Turbo difference combines weights, step count and guidance, so it does not isolate distillation.
- A shared non-native configuration is a separate, labeled experiment.

## Splits and generalization levels

Development hierarchies may shape interventions, thresholds and prompts. Validation hierarchies select between finished candidates. Held-out hierarchies are used once per frozen candidate.

Report each level separately. A gain at one level is not evidence for the next.

| Level | Evidence |
|---|---|
| Memorized mapping | Non-withheld concepts of a development hierarchy |
| Unseen concept, known category | `withheld` concepts of a development hierarchy |
| Unseen category, known domain | `transfer_level: unseen_category` |
| Unseen domain | `transfer_level: unseen_domain` |
| Other checkpoint, precision or architecture | Same prompts and seeds, different `model` in the manifest |

Do not use the names, images or states of withheld concepts to build or tune an intervention. The same holds for the names in validation and held-out hierarchies, also when they only serve as unrelated controls in a fit.

The judge is also a leakage path. Its decision rule is fitted on real photos of development hierarchies only, then frozen. Photos of the other hierarchies only measure its error. Do not refit the rule after generated images of a validation or held-out hierarchy have been judged.

Keep these five sets apart in every report: concepts known to exist, concepts that explicit prompts render, concepts that generic prompts express, concepts that an intervention reaches, and concepts that training added. The explicit-prompt set is a lower bound on what the model knows.

## Gates for learned modules

| Step | Needs |
|---|---|
| Design, code, tests with synthetic data | Nothing |
| Small reversible feasibility test, labeled exploratory | A measured gap between explicit and generic prompts that exceeds judge error, a sufficiency result with its controls at a named site, a frozen plan with an exit rule, and approval of the run |
| Larger training, or any claim that a module works | In addition: the module itself keeps explicit concepts, context and quality within the limits of the evaluation protocol, on concepts that its supervision did not contain |

- Whether context and quality survive can only be measured on the module. It is therefore an exit condition of the feasibility test and not an entry condition.
- Evidence that generic runs already hold weak traces of a concept is not a requirement. A module may add a choice that the unchanged run does not make, as long as the unchanged model can draw the concept by name.
- A module that reproduces the names of its supervision shows a memorized mapping. See the levels above.
