# Protocol: does Krea 2 draw the kinds that only the encoder's own list reaches?

**Status: done, see the [result](../results/krea2-enumeration-images.md). Fixed before the run.** Code: `semantic_expansion/slots/enumeration_images.py`. Plan: `experiments/enumeration-images.json`, all choices: `experiments/enumeration-images-draws.json`. One run, 30 Turbo images, at most five GPU minutes with loading (the runner stops at 4.75). No training, no downloads. The 25 reserved categories are not read.

**Question.** [One request for several kinds](../results/krea2-enumeration.md) shows that the encoder knows many kinds that its single answers never give. Does the image model draw them? Do images of several seeds then show more valid kinds?

## Arms

| Arm | Images | Conditioning |
|---|---:|---|
| `generic` | 5 | The prompt alone. One image shows *one* default, not the spread of the generic prompt |
| `single` | 10 | Two semantic seeds: the first two saved single answers (every token, T = 2) |
| `list` | 15 | Three semantic seeds: each picks one of the first 8 places of the saved list, with replacement |

- **One construction for both arms:** `<prompt>, ` and then the token ids of the answer, at most eight, through the complete encoder pass of the image model with its closing rows. The [image test before](../results/krea2-recurrence-images.md) showed that rows of the strongest tokens equal their own token ids exactly. It allowed four tokens. The run records the number of tokens and which answers pass four.
- **Diffusion seeds:** draw 1 uses 2111, draw 2 uses 2112, draw 3 uses 2113, in all arms. So a repeated choice still gives a new image, as in real use, and draws of equal number are matched. The generic image uses 2111.
- **Nothing is replaced.** Invalid, repeated and general choices stay.

## Categories and choices

The first five of the 24 narrow categories (at most 1.5 effective kinds in single answers) in the random order of the encoder run. The quality of their lists does not enter. A test repeats the draw.

| Category | Single, seeds 1 and 2 | List, seeds 1 to 3 (place) |
|---|---|---|
| a running bird | Peregrine (C), twice | Common Raven (3, C); Peregrine Falcon (1, C); Common Raven (3, C) |
| a french dish | Coq au vin, twice | Poulet à la crème (4); Ratatouille (3); Poulet à la crème (4) |
| a painting style | Impressionism, twice | Surrealism (5); Dadaism (6); Surrealism (5) |
| a puppet | String puppet, twice | Claymation figure (2); Cloth puppet (5); Wooden puppet (4) |
| a flat cooking pan | Frying pan, twice | Steel wok (3, C); Non-stick frying pan (2); Induction-compatible pan (5, G) |

C breaks a condition, G is too general, all others are valid kinds. The labels come from the blind encoder tests. **10 of 15 list choices are valid.** Nine of these ten have a visual kind that none of 48 single answers gave.

**Known before the run:** in all five categories both single seeds repeat one answer. That is what *narrow* means, and it limits the reading to such categories. *A running bird* has no valid choice in any arm. *A painting style* is a style and no object. It is judged by the look of the image.

## Labels

Shuffled copies with new names. The labels are published before the key is opened. The raters see the category prompt and no arm. One independent language model decides, a second one repeats all passes.

1. **Alone:** `kind`, `level`, `valid`, `in_category`, `hybrid`, `invented`, `morphology`, `quality`, `others`, `background`. Inside a category one string stands for one visual kind; synonyms and kinds that look the same share it.
2. **Every name of the category for every image:** `recognizable` and `morphology`. The names are all choices of both arms and two that nobody chose. *A running bird* has no valid list name, so ostrich and greater roadrunner are added by hand.
3. **Beside the generic image:** main object, scene, composition, color, light, style, secondary objects.

## Values

- **Choice:** validity and specificity, from the encoder tests.
- **Rendering**, all 15 list images: the chosen kind is recognizable, its form is correct. For valid choices and for all.
- **End to end:** valid choice, recognizable and correct form, out of all requests.
- **Another valid kind** than the chosen one, hybrids, invented or wrong forms, quality, main object as in the generic image, secondary objects.
- **Coverage at equal draws:** different valid kinds in the two single images against the exact mean over the three pairs of list images. Also the first two list draws alone, and with the generic image added.
- **Exploratory:** rendering against place, probability in the single request, and whether the first token was shut out there.

## Verdicts, fixed

| Question | Rule |
|---|---|
| **Rendering** of valid list choices | Fewer than 6: *not testable*. At least two thirds recognizable: *drawn*. At least half: *partly drawn*. Otherwise *mostly not drawn* |
| **Coverage** at two draws | More kinds in at least 3 of 5 categories and in the mean: *wider*. Only in the mean: *partly wider*. Otherwise *not wider* |

## Reading

- **A failed image does not show that Krea 2 lacks the kind.** The category words, the construction, an unclear name and missing knowledge can all cause it. The images give hints only, for example the generic object next to parts of the new kind. No further control runs here.
- Repeated choices are not independent evidence of rendering. Different answers are counted too.
- Five categories show large differences only.
