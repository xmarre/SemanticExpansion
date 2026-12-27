# Rating of names

`items.json` holds phrases from three texts, and one or two names for each phrase. `scenes.json` holds the texts. Judge each name alone. Use no web search.

Write one JSON line for each item to `names-labels.jsonl`: `{"id": "...", "labels": {"<name>": ["V", "reason in a few words"], ...}}`

- `V`: a real, specific kind of the phrase that fits this text. Minor spelling errors are allowed. A material, style, make or origin counts if it makes the object more specific and could be seen.
- `G`: names the phrase again, or adds nothing that could be seen.
- `W`: a real thing, but no kind of the phrase.
- `U`: invented, malformed, or not known as an existing thing.
- `C`: a real kind of the phrase that contradicts another statement of the text.
- `F`: a sentence, a list or an unfinished name.

If two apply, take the first in this order: F, U, W, C, G. Read all items once before you start, and check your labels once at the end for equal treatment.
