# Prompts with many marked phrases: 24 paired Turbo images

Fixed before any image or name of these prompts exists. Plan: [`experiments/marked-phrases.json`](../../experiments/marked-phrases.json).

**Question.** Does Krea 2 Turbo still draw the scene when 24 or more phrases of one prompt each receive a chosen name, and how many of the names become visible?

The answer decides whether the documentation of the node can recommend marking every phrase, or must advise a smaller number.

## Images

Three scenes: a tropical garden (24 marked phrases), a study (28, *a houseplant* marked twice) and a market (27). Two diffusion seeds, 2123 and 2124. 1536x1024, 8 steps, native Turbo settings, `anchored`, both optional checks off, weights and encoder as in the earlier node tests.

| Arm | Names inserted | Images for each scene | Purpose |
|---|---|---:|---|
| `plain` | none, same text without marks | 2 | what the prompt gives alone |
| `first-four` | first four names of `all`, first semantic seed | 2 | few names |
| `all` | every phrase, two semantic seeds | 4 | many names |

- The prompt text is the same in all arms. Only the inserted names differ.
- `first-four` takes the names of the first four phrases from `all` with the first semantic seed and inserts only these. The names are therefore equal by construction. The arm tests how many names the image model receives. It does not show what the node chooses when only four phrases are marked, because the node computes prompts with up to four marks in another layout.
- Semantic seeds come from a fixed hash rule in the plan. No seed is replaced because of its names.
- All names are computed and saved before the first image. A phrase without a usable name keeps its original text and stays in every count.
- If time runs out, complete the first diffusion seed in all scenes first, in the order `plain`, `all` (first seed), `first-four`, `all` (second seed).

## Record for each marked phrase

Marker index, phrase, slot, name, name tokens, status of every attempt with the raw tokens of failures, recovery method, seconds, cache hit, final fallback. For each prompt: token count before and after insertion, and the complete expanded text.

## Rating

Two fresh raters, blind to arm, seed and file name. Images have shuffled neutral names.

1. **Names, without images.** For each phrase and name: valid kind of the phrase in this scene, or the class of failure.
2. **Images, first pass, without names.** For each phrase in the prompt: is such an object visible (`yes`, `unclear`, `no`, `not judgeable at this size`), and which specific kind is it? For each of the 8 unmarked conditions of the scene: met, not met or unclear. Objects that the prompt does not ask for, or an object of the prompt drawn twice: number and description. Two objects merged into one: number and description. Composition: coherent, and photographic (yes or no).
3. **Images, second pass, after the first is frozen.** For each phrase, the rater sees two names in random order: the names of semantic seeds one and two. Which one does the image show: first, second, both, neither? This is asked for all arms. The `plain` images give the rate that arises without any insertion. Pairs with equal names are left out.

## Separate results

| Point | Value |
|---|---|
| Markers processed | reported entries of all marks. Must be complete |
| Usable names | before and after recovery, final fallback |
| Names that fit | step 1 |
| Names visible | step 3, own name in `all` against the same name in `plain` |
| Protected conditions | step 2, share met |
| Composition and photograph | step 2 |
| Extra and merged objects | step 2, number in `all` against `plain` |
| Omission and interference | step 2, phrases visible in `all` against `plain`. First four phrases: names visible in `all` against `first-four` |

## Reading of the outcomes

The unit is the pair of images with the same scene and diffusion seed. For `all`, the two semantic seeds are averaged. There are 6 pairs from 3 scenes, so intervals are wide. Values for each scene are always shown, and a rule must hold for both raters.

- **Marking everything is acceptable:** visible phrases and met conditions in `all` are each at most 5 points below `plain`, and every image is a coherent photograph.
- **Interference:** visible phrases or met conditions are 10 points or more below `plain`, and the direction is the same in all three scenes.
- **Otherwise inconclusive.** The report then gives the values and no recommendation for a maximum.
- **Names work:** own names are visible at least 20 points more often in `all` than in `plain`, in all three scenes.
- **Dilution by many names:** for the first four phrases, own names are visible 15 points or more less often in `all` than in `first-four`.

A successful name in the text is never counted as a successful picture. `not judgeable at this size` is left out of the shares and its number is reported.

## Change before the run

The first version marked only four phrases for `first-four` and compared the names afterwards. It was changed before any name or image existed, because the node uses another layout for prompts with more than four marks.

The count of extra and merged objects was added in the same way, after the [audit of the insertion](../architecture/semantic-insertion.md) showed that a name in a list reads like one more item.

## Conditional second part

Names in parentheses, `tropical plants (Staghorn Fern)`, with the names, scenes and seeds of `all`: 12 images. They are drawn only if the first part shows interference, or if `all` has on average at least one extra or merged object more than `plain` for both raters. Otherwise the present form has no shown fault that this arm could repair. The same raters' instructions apply, and `all` is rated again together with the new images.

## Limits known in advance

With typical names the scenes grow from 149, 175 and 190 text rows to about 294, 347 and 354. The images do not test prompts beyond 512 rows.

Three scenes and two diffusion seeds cannot prove safety. An insertion of many neutral words is not tested, so a loss cannot be divided between the length of the text and the meaning of the names. Small objects can fail because of the image size.
