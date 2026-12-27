# Judge the names

`names.jsonl` has one line for each prompt: the prompt, one phrase of it, and names in alphabetical order. Judge every
name by itself. Read no other project file or memory before you finish.

Write `names-labels.jsonl` in this folder, one line for each prompt:
`{"id": 0, "labels": [["V", "visual kind"], ["U", ""], ...]}`, in the order of `names`.

- **V** (valid): a real, specific and drawable kind of the phrase that can stand in this scene. A usual spelling variant
  is valid.
- **U** (not valid): invented or malformed, not a kind of the phrase, a sentence, impossible in the scene, or no more
  specific than the phrase.
- **Visual kind** for V: a short lower-case name. Names that would look the same in a picture get the same visual kind
  (for example "hairdryer" and "hair dryer").
