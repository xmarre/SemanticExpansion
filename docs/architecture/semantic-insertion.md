# What a marked phrase becomes inside Krea 2

State: node commit `2c1b5e1` (ComfyUI-ScaleLockedResidualDiffusion PR 35, base `c0dbffb`), with the tokenizer reader of PR 33 (`123b631`), ComfyUI `7ad7adb`. No GPU and no model weights were used.
Script and output: [`results/krea2-insertion-audit`](../../results/krea2-insertion-audit). Names in the examples come from a fixed table, not from the encoder.

Each statement below is marked: **code** (read in the source or executed on the real tokenizer), **measured** (earlier runs on the real model), **inferred**.

## Answer

The phrase stays. The node inserts the token ids of the name behind it, between commas. Nothing is replaced, masked or reweighted, and no conditioning rows are added after encoding. The complete new sentence goes through the text encoder once, as an ordinary prompt. **(code)**

| | Text |
|---|---|
| Written | `A greenhouse filled with [[tropical plants]]` |
| Encoded | `A greenhouse filled with tropical plants, Staghorn Fern,` |

The closing comma is real. It is left out only when one of `, . ; : ! ?` follows the marker directly.

## The path

1. **Parsing.** Inline weights are read first. Then the double brackets are removed.
2. **Choice.** For each new name, the encoder receives a separate request. It holds a stored instruction and this text: `Picture: A greenhouse filled with tropical plants Subject: tropical plants. Which specific kind is it? Answer with the name only.` The picture text is the full prompt without marks and without any chosen name. The states of this request are thrown away. Only the generated token ids stay.
3. **Splice.** The prompt is tokenized in pieces and the generated ids are placed between them.
4. **Encoding.** The spliced ids pass through Qwen3-VL-4B with weight 1.0 on every token. Hidden states of 12 layers are kept for each token.
5. **Prefix removal.** The 34 tokens of the system text and the user opening are cut off. The other rows are the conditioning.
6. **Image transformer.** Each row is fused from 12 layers to one vector. The text rows pass two refiner blocks, then join the image rows in 28 shared blocks. **(code)**

For the example, the image transformer receives 18 rows instead of 11:

| Row | 0 to 3 | 4, 5 | 6, 7 | 8 to 11 | 12 | 13 to 17 |
|---|---|---|---|---|---|---|
| Token | `A` ` greenhouse` ` filled` ` with` | ` tropical` ` plants` | `,` and a single space | `St` `agh` `orn` ` Fern` | `,` | closing chat tokens |
| Role | written | phrase | inserted | name | inserted | template |

The ids differ slightly from those of the same sentence typed by hand. A typed sentence has the one token ` St`. The splice has a single space token and then `St`. The image tests used this form.

## Consequences of the two networks

- **The encoder reads from left to right.** Rows before an insertion stay identical. Every later row is computed again with the name in its context. **(code; measured earlier on the real weights)** In the 24-marker example, only the first 11 of 126 rows are unaffected. The unmarked words keep their tokens, but their states change.
- **The image transformer has no order for text.** All text rows have position 0. Shuffling the rows of a small random model changes the result only by rounding (7e-7), and removing one row changes it by 4%. **(code)** So the link between `tropical plants` and `Staghorn Fern` exists only in the content that the encoder wrote into the rows. There is no separate link.
- **The phrase rows do not contain the name of their own marker.** The name comes after them. Its information is in the name rows, the closing rows and later words. In earlier image tests the name rows carried the plant and the closing rows alone did not. **(measured)**

## Behavior with other features

| Feature | Behavior **(code)** |
|---|---|
| Several markers | Each name is chosen from the prompt as written. The choices do not see each other. All names enter one sentence and one encoding. |
| Equal phrases | They share one pool. The second takes another entry. The request does not say which occurrence is meant. |
| Different, related phrases | Nothing prevents the same name for `tropical plants` and `exotic flowers`. |
| Inline weight around a marker | `([[tropical plants]]:1.4)` weights 10 rows: phrase, commas and name. The user guide states that the name is not weighted, which is wrong. |
| Weight directly behind a marker | In `[[plants]](pot:1.3)`, the weight of `pot` also takes the name. A space or comma between them avoids this. |
| Semantic targets | They match only written text, never a name. The rows are correct after many insertions. A target that spans a marker stops the node, because the name splits it. |
| Selection in the Text Box | It uses positions, moved across the insertions. A selection that contains a marker also contains its name. |
| Token Guidance | It adds the logarithm of the gain to the attention of the selected text rows, for image queries only. It never changes the inserted ids. Names add no groups. |
| Wildcards | Text from a wildcard is expanded before the node sees it. With a connected provenance record, a marker that contains wildcard text is not expanded and **its brackets reach the encoder**, with a warning. Without the record, it is expanded normally. |
| Scale-Locked refinement | All stages receive the same conditioning object. The names are not chosen again. |
| LoRA on the text encoder | It acts on both the choice and the final encoding. Each patch state has its own pools. |
| LoRA on the image model | It does not affect the choice. Its trigger words stay in the prompt and are part of the picture text of each request. |
| Escapes, embeddings, own chat template | `\(` and `\)` work. A prompt with embeddings or its own template is encoded without names, with a warning. |

## Many markers

**No new alignment problem.** With 1 to 256 markers, every reported phrase row and name row decodes to the right text, and the ids rebuild the expanded sentence. **(code)**

**Length.** ComfyUI sets no limit for Krea 2, and the encoder configuration allows 262,144 positions. The official pipeline (diffusers 0.43.0) uses 512 text rows, of which 507 are for the user text, and cuts longer prompts. Its source says that this position layout matches the training. **(code)** More than 512 rows therefore probably leaves the trained range of the image transformer. **(inferred, no image test)**

One marker adds about 6 rows: comma and space, 3.55 name tokens on average (176 stored names, maximum 8), and a closing comma for 50% to 61% of the markers of these scenes.

| Scene of the marked-phrase protocol | Markers | Rows as written | Rows expanded, projected | Markers at 512 rows, same density |
|---|---:|---:|---:|---:|
| garden | 24 | 149 | 294 | 41 |
| study | 28 | 175 | 347 | 41 |
| market | 27 | 190 | 354 | 38 |

**Share of attention.** All text rows compete in one softmax with the image rows. In the 24-marker example the text grows from 126 to 267 rows. Of the 141 added rows, 81 are name tokens and 60 are commas and spaces. If all rows drew equal attention, the share of each written word within the text would fall to 47%. Real attention is not equal, so this shows the direction and not the size. **(inferred)** Nobody has measured it with many names.

**Grammar.** In a list, a name looks like one more item:

`filled with tropical plants, Staghorn Fern, flowering shrubs, Hibiscus, palm trees, Coconut Palm, climbing plants, ...`

Nothing says that the fern explains `tropical plants`. The likely error is an extra or merged object. **(inferred)** The comma also damages some positions: `(with tropical plants, Staghorn Fern,)` and `small tropical bird, Toucan,'s nest`. A marker should enclose a complete noun phrase, without a possessive or a hyphen behind it.

## Recommendation

Raising the marker limit does not depend on a change of the insertion. Keep the present form for that work. The open phrase must stay: replacing it lost the category in an earlier test, for example a spider name that was drawn as an insect. **(measured)**

One alternative is worth a separate image test: parentheses, `tropical plants (Staghorn Fern)`. They bind the name to its phrase inside lists, need no comma at the end, and cost about the same number of rows. Test: the same names, scenes and diffusion seeds as the arm `all` of [the marked-phrase protocol](../experiments/krea2-marked-phrases.md), 12 images.

- **Fewer extra or missing objects than with commas, and names equally visible:** offer the new form as a separate setting or a new version.
- **No difference:** keep the commas.
- **Both forms lose objects against the plain prompt:** the number of rows or names is the more likely cause. Then the form is not the place to work.

A change of the form changes the images of existing workflows, so it must not be silent.
