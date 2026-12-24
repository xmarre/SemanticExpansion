# Replacement training text: rules fixed before the text was written

The first training text, written by the frozen encoder, [did not pass](../results/krea2-learned-feedback.md). This file fixes the rules for its replacement. The failed text and its reading stay unchanged as evidence. Architecture, comparison arms, splits, verdicts and stop rules of the [training protocol](krea2-learned-feedback.md) stay as they are.

**No training follows from this file.** The text is frozen in one commit, reviewed by an independent reader, and the training needs its own release.

## Order of construction

1. A category that people use, with at least eight established kinds.
2. Its inventory: the kinds, written before any request.
3. Properties that several kinds of the inventory share.
4. A request for each property. Its answers are members of the inventory by number, so a request cannot create a name.
5. Two requests can be joined. "A and B" gets the names in both sets. "A or B" gets the names in either set, and it is used only if both parts begin with the same word. A joined request with nearly the same answers as another one (overlap 0.8) is left out.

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
- The request does not repeat an answer, unless the category itself holds the word. Four forms count as a repeat: a common word (compared by its first four letters after plural, hyphen and spelling are removed), a word inside another one ("corn", "popcorn"), a second name of the answer in WordNet, and a synonym of a word of the request in WordNet. Such an answer leaves this request and stays in the inventory.
- Training reads a request only if at least two of its answers may train. Names that are withheld for the evaluation do not count.
- A request that describes one kind only is not used, also if a second name could fit by chance.

## Evidence for names

Each name gets the strongest class that applies:

| Class | Meaning |
|---|---|
| `member` | WordNet 3.1 holds the name below a sense of the category |
| `known` | WordNet 3.1 holds the name in another place |
| `reference` | A reference page that was opened names it as a kind of this category |
| `written` | Only the writer supports it |

`written` does not mean wrong, because WordNet has few modern and technical terms. A random sample of 100 `written` names is checked on the web, and at most 10 may lack support. A name is supported if a page of a reference work, a museum, a trade source or a specialist describes it as a kind of the category.

All names without a WordNet entry are also read a second time. Names that leave are listed with a reason in `training/replacement/withdrawn.txt`. Where two inventories use different names for one kind, `training/replacement/one-name.txt` sets the name that stays. WordNet synonyms of names in the text are stored, so the overlap report also counts a kind that training knows under its second name.

## Acceptance

The eight criteria of the first text stay unchanged: member at least 80%, fits 75%, narrows 80%, leaks at most 5%, real at least 90%, visual 85%, redundant at most 20%, wrong names in 60 lists at most 20%. The split needs at least 1,000 training, 48 near and 48 far categories. In addition, by rule for the whole text:

- every request follows the rules above,
- at least 80% of the training categories have three requests or more,
- the check of the `written` names passes.

If too few categories remain, the real number is reported, and the protocol is reconsidered before any training. No category is added only to reach a number.

## Membership check of the encoder

The limit comes from one half of the known pairs, and the other half judges it, as before: at least 80% of the right pairs kept, at most 20% of the wrong ones accepted. `training/membership-groups.txt` holds harder pairs in five groups, also in two halves that share no category. They are reported apart and never set the limit:

| Group | Holds |
|---|---|
| close | Real kinds of a neighbor group, so wrong members |
| invented | Plausible names of no known kind |
| attribute | A description with a color, material, size, place or state in place of a kind |
| ambiguous | Names on whose membership sources or speakers disagree |
| valid | A second membership that is right |

**The check answers whether the encoder accepts a name. It does not decide whether a kind exists.** The names of the replacement text are established before the encoder reads them. Its scores are therefore reported, and they remove no name and no answer.

Its rejections are used in one direction only, as a reason to look again: 60 names of the class `written` that the encoder rejects are drawn by a hash and checked on the web. If more than 10% of them have no support, all `written` names that the encoder rejects leave the text.

## Review files

- A random sample by hash: 150 relations and 60 inventories, 30 of the relations also for a person.
- A second, separate sample by stated risks: `written` names, requests with two answers only, names in several categories, names with an attribute word, and names that the encoder rejects.
- The report of the overlap covers everything that training reads: names, category phrases and requests, after the split.
- The amount of data is compared with the [artificial world](../results/learned-feedback-simulation.md) in which the choice transferred.
- The blind files hold no judgment, score, class or decision. The key is a separate file.
