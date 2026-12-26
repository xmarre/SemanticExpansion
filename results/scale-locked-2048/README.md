# Ripple patterns of the Scale-Locked node at 2048x2048

Node: `Krea2TurboFlowAlignedRegenerate`, mode `trajectory`, ComfyUI-ScaleLockedResidualDiffusion `44ad155`. Krea 2 Turbo,
Euler, `simple`, ordinary prompts, diffusion seed 2201, planner 1.0 MP unless stated. No production default was changed.

**Result: in these pictures the pattern appears when the second high-resolution stage uses coupled restart noise at a low sigma. A low step
count is not the cause: more steps after the same release make the pattern stronger.**

## What the settings do

- The lock sigma selects a point of the schedule. At 8 steps the points are 0.6546 and 0.5128, so **0.60 and 0.65 are
  the same setting**. The table of the real model confirms this. The fourth cell therefore needs no picture.
- 1.0 MP means 1,000,000 pixels. The planner is 992 px wide and the area growth is 4.26, above the limit of 4. The node adds a stage:
  992, 1424, 2048. Both later stages start at the release sigma. With 1.05 MP the planner has 1024 px and one stage follows.
- The second stage adds noise to the finished 1424 px image. The default `restart_noise=coupled` derives this noise from the noise
  that made the image. Noise and image are then not independent, as the model assumes.

## Pictures

The visible pattern is a woven grid with a period of 8 px, one latent cell. Measure (`grid_measure.py`): share of textured 128 px
windows in which the power at 8 px exceeds 8 times that of the neighboring periods. The measure was fixed on the
earlier pictures, before the six new ones existed.

| Scene | Steps | Lock | Other change | Release | Steps per stage | Grid windows | Sampling |
|---|---:|---:|---|---:|---:|---:|---:|
| 0 | 8 | 0.60 = 0.65 | | 0.513 | 2 + 2 | 2.8% | 11 s |
| 0 | 12 | 0.60 | | 0.513 | 3 + 3 | 7.0% | 16.3 s |
| 0 | 8 | 0.60 | 4 steps in each stage | 0.513 | 4 + 4 | 15.3% | 17.9 s |
| 0 | 12 | 0.65 | node default | 0.612 | 4 + 4 | 0.2% | 20 s |
| 0 | 8 | 0.66 | | 0.655 | 3 + 3 | 0.2% | 14.3 s |
| 0 | 8 | 0.60 | `restart_noise=independent` | 0.513 | 2 + 2 | 0.4% | 10.9 s |
| 0 | 8 | 0.60 | planner 1.05 MP, one stage | 0.513 | 2 | 0.9% | 9.0 s |
| 2 | 8 | 0.60 | | 0.513 | 2 + 2 | 2.2% | 11 s |
| 2 | 8 | 0.60 | 4 steps in each stage | 0.513 | 4 + 4 | 24.1% | 18.0 s |

Finished planners: 0.3 to 0.6%. The planner pictures of the three 8-step runs with 1.0 MP are pixel-identical. The expanded prompt
follows the same course: 2.7% (8 steps, 0.60) and 0.2% (12 steps, 0.65); scene 2 expanded: 0.8%. `sheet.jpg` and `detail.jpg` agree
with the measure by eye.

- **Step count:** not the cause. At the release 0.513 the grid grows from 2.8% to 7.0% and 15.3% with 2, 3 and 4 steps per stage.
- **Lock sigma:** acts only when it moves the release. An earlier release removes the grid at 8 and at 12 steps.
- **Interaction:** the old comparison (8 steps, 0.60 against 12 steps, 0.65) improved because of the release, not because of the steps.
- **Mechanism:** changing only the restart noise removes the grid with the same planner, release and steps. The run
  without the second stage is also nearly free of it. How the model turns the dependence into a grid was not measured.

## Limits

- One diffusion seed. The noise change was tested on one scene with one new noise draw. The step effect was seen on two scenes.
- The 1.05 MP picture has another planner, so its content differs. It supports the noise result and does not prove it alone.
- With independent noise and 2 + 2 steps, the wall and the background face look soft. Independent noise with more steps is untested.
- The measure sees only the regular grid. Repeated contours and softness were judged by eye, openly, by the author.
- Ghosting, the reason for the lock sigma 0.60 in the production workflow, was not tested. An earlier release gives
  the high-resolution stage more freedom, so 0.66 may bring it back.

## Consequence

To keep 0.60, `restart_noise=independent` is the setting to try. Without a noise change, use 0.66 at 8 steps or 0.65 at 12 steps, and never
add steps at the low release. Before `independent` becomes a default, compare it at 0.60 with 2, 3 and 4 steps per stage on several seeds,
with ghosting as a second endpoint.
