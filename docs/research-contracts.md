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
| `calibration` | `calibration/<judge_id>/<hierarchy_id>.json` | Judge error on images with known labels |
| `measurement` | `results/<experiment_id>.json` | Reported numbers |

Run directories go under `runs/`, which Git ignores. Commit the manifest, prompts, image records, judgments and measurements of a reported experiment under `results/<experiment_id>/`. Do not commit weights, papers or bulk images.

Records reject unknown fields. Use `extra` for fields of one experiment. A field that a second experiment needs goes into the schema.

Rules that the schema cannot express:

- Guidance scales differ between implementations. Krea's code computes `cond + g*(cond - uncond)`, ComfyUI computes `uncond + s*(cond - uncond)`, and `s = 1 + g`. Record the passed value, its convention and `standard_cfg_scale`.
- An expanded prompt is frozen as data before generation, with its source and every listed concept that it names. Use the `seeds` field when the text differs per seed.
- Methods that couple the samples of a batch, such as contextual repulsion, make those images dependent. Resample batches for intervals, and compare methods at equal batch size.
- Record failed samples with `status: failed`. They stay in the denominator.

## Code layout

| Path | Content |
|---|---|
| `semantic_expansion/records.py`, `schemas/` | Shared records |
| `semantic_expansion/judge/`, `metrics.py` | Judge, calibration and coverage statistics |
| `semantic_expansion/backends/` | Model-specific generation code |
| `semantic_expansion/interventions/` | Internal interventions |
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
- Text conditioning for a fixed prompt is constant across diffusion seeds. Outcome differences between seeds therefore come from noise that interacts with constant conditioning. They cannot be predicted from text states alone.
- A constant conditioning state can still give a multimodal image distribution, and a deterministic change can move probability between its modes. Test deterministic and stochastic interventions separately. Per-sample semantic randomness is a hypothesis, not a requirement.

Each intervention declares whether token count, attention mask, token positions, layer stack, context words and model state are matched. `differs` is allowed, but the text of the result must name it as a possible explanation.

## Raw and Turbo

- Each variant runs with its own documented configuration. Set `native_config` to true only when all settings match, and cite the source in `justification`.
- Compare each variant's distribution with its own explicit-prompt reference. A direct Raw–Turbo difference combines weights, step count and guidance, so it does not isolate distillation.
- A shared non-native configuration is a separate, labeled experiment.

## Splits

- Splits separate whole domains. Development domains may shape interventions, thresholds and prompts. Validation domains select between finished candidates. Held-out domains are used once per frozen candidate.
- `withheld` concepts inside a development domain test transfer to unseen concepts. Do not use their names, images or states to build or tune an intervention.
- Judge calibration may use real photos of every domain, because it does not touch the generator. Judge thresholds are fixed before any generated image of a held-out domain is judged.

## Gate before adapter training

Training starts only after all three exist: a measured gap between explicit and generic prompts that exceeds judge error, a sufficiency result with its controls at a named site, and a check that the change preserves context and quality.
