# Protocol: the ladder's choices with the marked phrase left open

**Status: done at the second start, [result](../results/krea2-phrase-open.md). Fixed before the first start.** Code: `semantic_expansion/slots/phrase_open.py`. Plan: `experiments/phrase-open.json`. One run, 10 Turbo images, at most 2.5 minutes with loading. No training, no downloads, no new choices. The 25 reserved categories are not read.

**Question.** The [ladder with a closed phrase](../results/krea2-phrase-ladder.md) changed two things at once: more kinds appeared, and four subjects disappeared. Which part caused which effect?

## Arms

| Arm | Choice | Phrase for the image model | Images |
|---|---|---|---:|
| `plain` | none | open | 15 saved |
| `appended` | first path | open | 15 saved |
| `closed` | ladder | closed | 15 saved |
| `open` | ladder | open | **10 new**, 5 saved |

- The new images use the saved token ids of the ladder, the construction of the first path, the same diffusion seeds and the same settings. The run checks tokens, text and row count of each conditioning against the record.
- In five places the first path already has the same tokens and the same diffusion seed: camping gear 1, artillery 2, bag 3, spider 1, fish 1. Its saved images are used.
- **`closed` against `open` shows the mask:** 15 pairs, same choice and seed. **`appended` against `open` shows the choice:** same construction, same seeds.

## Time

The model files are read and the modules imported once before the start. After loading, the runner compares the remaining time with 6.3 s for each image. **If not all ten images fit, it stops before the first one.** It ends at 145 s from the start of the process, loading included.

## Labels

All 55 images are mixed under new names and labeled again by two raters with the [criteria](../../results/krea2-phrase-ladder/criteria.json) and names of the last test. Labels are published before the key is opened.

## Values

| Question | Value |
|---|---|
| Primary, as before | Different valid visual kinds among the three images of a prompt, counted only with all five conditions kept |
| Mask | Subjects recovered and lost, own choices newly or no longer recognizable, conditions gained and lost, over 15 pairs |
| Weak names | The same values apart for *Ctenidae*, *Schizocosa ocularis*, *Lycosa sp.* and *Cannnon* (scientific or misspelled), and for the 11 other names |
| Choice | Different valid kinds, valid and recognizable choices, both paths with an open phrase |
| Apart | Hybrids, unintended writing, each condition, quality |

| Verdict | Rule |
|---|---|
| Against the plain prompt | As in the [first test](krea2-phrase-images.md): *works* needs a higher primary value in at least three of five prompts and in the mean, and fewer than three images more that lose a condition |
| Between two paths | *Better*: at least two kinds more in total and more in at least two prompts. *Worse*: at least two fewer. Otherwise *no clear difference* |

**Expected if the open phrase carries the category:** the weak names get their subject back. **Expected if it also competes:** some of the other names are no longer recognizable.

These five prompts have been evaluated several times, and the choices are known. The result explains the last test. It confirms nothing for other prompts.

## Added after the first start

Loading took 102 s, so the ten images did not fit and the runner drew none. Two causes were found. The hashes of the model files (31.8 GB) are cached in the checkout, and a new checkout computes them again within the time limit. The operating system also emptied its file cache during the load. `prepare` now computes the hashes before the start, without the GPU. All other parts stay as they are.
