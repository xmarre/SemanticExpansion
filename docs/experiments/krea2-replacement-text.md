# Replacement training text: rules fixed before the text was written

The first training text, written by the frozen encoder, [did not pass](../results/krea2-learned-feedback.md). This file fixes the rules for its replacement. The failed text and its reading stay unchanged as evidence. Architecture, comparison arms, splits, verdicts and stop rules of the [training protocol](krea2-learned-feedback.md) stay as they are.

**No training follows from this file.** The text is frozen in one commit, reviewed by an independent reader, and the training needs its own release.

## Order of construction

1. A category that people use, with at least eight established kinds.
2. Its inventory: the kinds, written before any request.
3. Properties that several kinds of the inventory share.
4. A request for each property. Its answers are members of the inventory by number, so a request cannot create a name.
5. Two requests can be joined. The answers are then the names in both sets.

No number of categories is set for a domain. Categories without enough kinds are left out.

## What counts as a kind

| Class | Used? |
|---|---|
| Established kind with an own name ("claw hammer") | Yes |
| Kind whose established name holds an attribute ("red panda", "white wine") | Yes, if the name stands for the kind and not only for the attribute |
| Second name of a kind in the same inventory | No, one name stays |
| Object with a color, size, material or place ("red flail") | No |
| Free composition ("narwhal fur vest"), invented or unsupported name | No |

## Requests

- A property separates kinds: habitat (H), function (F), origin (O), period (P), structure (S), biology or physics (B), context of use (C), style or class (Y). A background or a color of one object is no property.
- At least two compatible names, and at most three quarters of the inventory.
- No word of an answer stands in the request, unless the category itself holds it. Words are compared by their first four letters after plural, hyphen and spelling are removed. Aliases from WordNet count as names of the answer.
- A request that describes one kind only is not used, also if a second name could fit by chance.

## Evidence for names

Each name gets the strongest class that applies:

| Class | Meaning |
|---|---|
| `member` | WordNet 3.1 holds the name below a sense of the category |
| `known` | WordNet 3.1 holds the name in another place |
| `reference` | A reference page that was opened names it as a kind of this category |
| `written` | Only the writer supports it |

`written` does not mean wrong, because WordNet has few modern and technical terms. A random sample of 100 `written` names is checked on the web, and at most 10 may lack support.

## Acceptance

The eight criteria of the first text stay unchanged: member at least 80%, fits 75%, narrows 80%, leaks at most 5%, real at least 90%, visual 85%, redundant at most 20%, wrong names in 60 lists at most 20%. The split needs at least 1,000 training, 48 near and 48 far categories. In addition, by rule for the whole text:

- every request follows the rules above,
- at least 80% of the training categories have three requests or more,
- the check of the `written` names passes.

If too few categories remain, the real number is reported, and the protocol is reconsidered before any training. No category is added only to reach a number.

## Membership check of the encoder

The limit comes from one half of the known pairs, and the other half judges it, as before: at least 80% of the right pairs kept, at most 20% of the wrong ones accepted. New groups are reported apart, each with two halves that share no category: invented names, attribute names, ambiguous names, valid overlaps. **The check answers whether the encoder accepts a name. It does not decide whether a kind exists**, so its result for invented names is a measurement and no gate.

## Review files

- A random sample by hash: 150 relations and 60 inventories, 30 of the relations also for a person.
- A second, separate sample by stated risks: `written` names, requests with two answers only, names in several categories, names with an attribute word, and names that the encoder rejects.
- The blind files hold no judgment, score, class or decision. The key is a separate file.
