# Protocol: a flow that learns the way from the linear map's point to one kind

**Status: done, [result](../results/krea2-residual-selector.md). Fixed before the training. Exploratory, on categories that were used before.** Code: `semantic_expansion/slots/residual.py`. Stored states only: no images, no new text, no encoder pass. At most 5 GPU minutes with loading and evaluation, the runner stops at 4.6.

The linear map from the encoder's expectation to the code space finds the right region (nearest kind valid in 40 to 51% of unseen categories), but gives one answer. The present flow gives several answers, but only 22 to 24% are valid. Question: does a flow choose better if it starts from the map's point and learns only the deviation?

**25 unseen categories stay reserved.** The code removes them from every group, from the inventory of answers and from the reading, and refuses to draw them.

## The two arms

Let x be the stored code of a listed kind, c the expectation, a(c) the point of the linear map, all of length 1, and z normal noise. Both arms learn a velocity from z to a target.

| | Present flow | Residual flow |
|---|---|---|
| Target | (x − m) / s | (x − a(c) − m') / s' |
| m, s | mean and spread of all trained codes | mean and spread of the deviations x − a(c) |
| Answer | direction of s·y + m | direction of a(c) + s'·y + m' |
| Network, start values, prompts, kinds, noise, dropout, steps, optimizer | same | same |
| Input of the network | c | c, and **not** a(c) |

Both run in one loop with the same random numbers.

**Is this only a change of coordinates?** In the limit of unlimited data and a perfect network: **yes.** Both targets describe the same distribution of x for each c, because a(c) is a fixed function of c. A gain can therefore come only from learning with limited data:

1. An untrained or strongly damped network gives answers around a(c), and not around the mean of all kinds. For a new prompt, errors fall back to the linear map.
2. The network need not learn the location. The deviation has a smaller spread, so the same loss weighs differences between the kinds of one category more.
3. The point of a training prompt comes from another map than that of a new prompt. The deviation in training includes the honest error of the map.

The test measures whether this bias helps. A gain would not show that the present flow *cannot* learn it.

**No leak through the point.** Training prompts get the point from a map that was fitted without any prompt of their category (10 parts). The narrower requests stand in the part of their category. Dev and unseen prompts get the map of all training prompts. What remains: the scaling of the expectation was fitted on all training prompts without targets, and other categories can hold the same kind. Check: the mean angle between the point and the real kinds, for training prompts with and without their own category, and for new prompts. If training prompts came much closer than new ones, the deviation would be too small in training.

## Before the training

Exact codes must pass both coordinate systems and the judgment (at least 0.99 the same kind, for trained and dev names). Else the run stops.

## Checkpoints

Eight looks up to 16,000 steps. Each look records **location** (own category first) and **commitment** (listed kinds, nearest against next distance) apart, on training and dev categories. Dev categories choose the best look by the same rule for both arms: share of listed kinds, plus share of listed and clear kinds, from the code itself. The best and the last look are kept and judged.

## Controls

| Source | Question |
|---|---|
| **Present flow** | Main comparison |
| **Random residuals:** deviations of random training prompts, each turned to the *same angle* as the residual flow's own answer | Does the learned direction matter, or only the distance? |
| **Kinds drawn by similarity to the point**, width 10, from the same inventory | The simplest random choice around the point |
| **Point alone**, strength 0 | Reference without a choice |

**Strength,** without training: answers of both flows at 0.5, 1 and 1.5 of the way from the point. Three fixed values, no search.

**Reader:** one reader serves all arms. It trains on exact codes of trained kinds and never sees an arm. The main result is read before the reader, so no reader can cause a difference between the arms.

## Measures

**Automatic,** 48 training, 41 dev, 65 near and 67 far categories, 32 answers each: angle to the point, length of the deviation, its radial and tangential part, its direction against the ways to listed kinds, angle between answers, location, clarity, distance to the nearest kind and to the nearest *trained* kind, listed kinds that never trained, different kinds, share of the most frequent kind, and the same after the reader. The inventory is all stored kinds. Codes that were read after the tested prompt never count. The angle of real listed kinds to the point is the reference for the geometry. Values are stored for each category.

**Blind reading:** the 60 unseen categories of the [whole-name test](../results/krea2-whole-name.md), 5 answers of each source, one letter for each kind, without the source. Letters are published before the key.

## Verdict

By the reading, best looks, before the reader, paired over 60 categories. "Better": the 95% interval of the difference lies above 0.

| Residual flow against present flow | Verdict |
|---|---|
| Interval of the valid share below 0 | **Worse** |
| Interval includes 0 | **No difference shown** |
| Better, but fewer different valid kinds on average | **More valid answers, but fewer kinds.** Not a success |
| Better, no fewer kinds, but not better than random residuals *and* draws by similarity | **The point does the work, not the learned way** |
| Better, no fewer kinds, and better than both controls | **The learned way chooses better** |

A failure does not show that new training text is needed. It must first be located: representation (exact kinds), optimization (training categories), sampling (strength), coverage (kinds that never trained), geometry (angles) or generalization (training against unseen categories).

## Limits

One training seed. The categories informed the design. The judged kind is the nearest stored one, not what an image shows. The reader of the pairs is a language model that may know the background of the project.
