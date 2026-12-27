# Judge the names

`names.jsonl` has one line for each prompt: the prompt, one phrase of it, and names in alphabetical order. Judge every name by itself, without a word rule. Read no other file, project note or memory before you finish.

Write one line for each prompt: `{"id": 0, "labels": [["V", "visual kind"], ["U", ""], ...]}`, in the order of `names`. One letter for each name:

- **V**: a real, specific and drawable kind of the phrase that fits the whole prompt. Usual spelling variants are valid.
- **G**: a member of the phrase, but too general for one look, or no more specific than the phrase.
- **C**: a real kind of the phrase that contradicts another statement of the prompt or cannot stand in this scene.
- **W**: a real thing, but no kind of the phrase, or it breaks a restriction inside the phrase.
- **U**: invented, malformed or meaningless.
- **F**: a sentence, or a wrong grammatical number. The phrase tells how many things the picture needs. A name works in the singular for a kind (*violin* for *three string instruments* is valid), but a plural for a single thing is F.

If two letters fit, take the first that applies in the order F, U, W, C, G.

**Visual kind** (only for V, else an empty text): a short lower-case name. Names that would look the same at normal picture size get the same visual kind (*hairdryer* and *hair dryer*, *nightstand* and *bedside table*).
