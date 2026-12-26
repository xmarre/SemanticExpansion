# Check of the hardened ComfyUI node

Implementation: ComfyUI-ScaleLockedResidualDiffusion PR 35, revision `2eeee9d` for the text part, `03ad94e` for the
image part. The second revision only refuses sentences as names and compares names without spaces. ComfyUI 0.50.0, PyTorch
2.15.0+cu134, `qwen3vl_4b_fp8_scaled`, `krea2_turbo_bf16`, 8 Euler steps, guidance off.

## Text results

- **Equality:** expansion off, and expansion on without a marker, give the same tensors as `CLIPTextEncode`.
- **Repeatability:** a new process repeats 12 of 12 answers in another order.
- **Patches:** a LoRA on one encoder layer gets its own pool. Its second use and its clone hit the cache. The base pool
  stays unchanged. The patch did not change the tested name, so this shows separate storage, not another choice.
- **Saved pools of the two fresh-prompt tests:** 63 of 96 entries repeat exactly. Five of 12 pools repeat completely, two
  differ from the first entry on. Requests, tokens and noise are equal, so the likely cause is the different numerical path
  (this run: ComfyUI layers with stored prefix rows). After one difference, the later entries see another exclusion list.
- **Sentence as a name:** one entry was "Bulk carrier is excluded.". The random seeds gave two more. The node now
  refuses such answers.

### Random semantic seeds

12 prompts, 8 random seeds each, the same seeds for both modes. One language model rated the names from alphabetical lists
that did not show the mode. `python names_score.py` repeats the table.

| Seeds | Valid | Different valid kinds, 8 images | 3 images | Mean time for a new seed |
|---|---:|---:|---:|---:|
| 0 to 7, pool | 64% | 4.9 | 1.9 | 0.25 s |
| random, pool (`fixed_8`, computed) | 64% | 3.3 | 1.7 | |
| random, `anchored` | 72% | 4.2 | 2.0 | 0.24 s |
| random, `independent_blocks` | 76% | 4.6 | 2.1 | 0.92 s |

- `independent_blocks` against `anchored`: 0.4 kinds more in eight images, with a standard error of about 0.4 over the 12
  prompts. The test cannot separate them and does not prove that they are equal.
- `anchored` costs a quarter of the time for each new seed.
- Entry 0 has an empty exclusion list: valid in 9 of 10 cases (`anchored`) and 10 of 10 (`independent_blocks`). Entries 1 to 7:
  60 and 63 of 86.
- Names for the two-marker scenes: valid in 33 of 47 cases, from 2 of 8 (kitchen appliance) to 8 of 8 (road vehicle).

### Repeated names

- `expand_reject_duplicates` on the ship prompt, whose pool repeats names: one entry recovered, one kept its repeated name
  after two retries, and one stayed without a name. The option helps but gives no guarantee.
- One phrase marked twice, 8 random seeds: two different names for 8 of 8 seeds in `fixed_8` and for 7 of 8 in `anchored`.

## Images

Three new scenes with two markers each, four diffusion seeds. The ordinary prompt and the expanded prompt share each
diffusion seed, and the expanded one takes semantic seeds 0 to 3 of `fixed_8`. Two more images show semantic seed 1 at
2048x2048. A language model labeled shuffled pictures without the settings or the chosen names, and the labels were frozen before
the comparison. The 24 pictures of 1024x1024: `sheet.jpg`.

| 12 images each at 1024x1024 | Ordinary prompt | With expansion |
|---|---:|---:|
| Different kinds, confirmed (six phrases, at most 24) | 3 | 17 |
| Different kinds, confirmed and probable | 6 | 20 |
| Conditions met, of 48 | 43 | 45 |
| Conditions failed | 4 | 3 |

- **Chosen against drawn:** 19 of 24 names appear as chosen (15 confirmed, 3 probable, 1 ambiguous), one is compatible (War
  Memorial, drawn as an obelisk), four are not recognizable: Lavash pastry, Mixing Bowls, Cannoli Maker and Time Capsule
  Monument. The match is a judgment of the author of this record, who knew the names (`image-choices.jsonl`).
- **Conditions:** all failures are the pastry on the wrong side of the appliance. The ordinary prompt has the same fault.
- **Doubtful choices:** a sparrowhawk is no small bird. The motorcycle appears beside a second vehicle. The time capsule monument carries its
  name as text.
- **2048x2048:** `Krea2TurboFlowAlignedRegenerate` in `trajectory` mode, planner 1 MP. Both expanded images keep the kinds of semantic
  seed 1. The terrace shows ripple patterns with 8 steps and lock sigma 0.6. **The ordinary prompt shows the same patterns
  at these settings, so they do not come from the expansion.** With the node defaults (12 steps, 0.65) they mostly
  disappear in both images. The run does not separate the step count from the lock sigma. At 8 steps the face in the
  background is more blurred in the expanded image than in the ordinary one. One scene and seed, compared openly by the author:
  `large.jpg`.
- **What this does not show:** there is no arm with a neutral insertion or a fixed valid name. Earlier tests found that any insertion
  already adds some variety. Three scenes and one rater give no general rate.

## Cost

564.3 s of GPU time on the host clock for 30 images: text 162.5 s, restart 10.1 s, images 208.7 s, second 2048x2048 run 183.0 s,
loading included. Sampling takes 3.9 s for an image of 1024x1024 with and without expansion. For 2048x2048 it takes 11 s with 8 steps
and 20 s with 12. Allocated memory stays at 31.2 GB, the peak is 36.5 GB.

`answers.jsonl` holds the seconds of every random seed. The median is 0.19 s for `anchored` and 0.89 s for `independent_blocks`.
The slowest `anchored` value (2.6 s) is the first draw after the patched encoder was in use.

## Limits

One rater for the names and one for the pictures, both language models. The rows of the raw log are not included, `answers.jsonl` holds every
answer that the score uses. The committed file names its seeds `semantic_seed`, because the seed check reads
the field `seed` as an image seed. The runner writes `seed`. The times are from the raw log. Image seeds: 2200 to 2203, registered in contract 2.10.
