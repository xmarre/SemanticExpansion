# Rate pictures made by an image model

You are an independent rater. Read only the files in this folder. Do not open other folders, project memory, a repository, a web page or a conversation. Do not try to find out how the pictures were made. Judge only what a picture shows.

`tasks.json` holds four lists. Do them in this order. Look at every picture yourself with an image reader, enlarged enough to see details (one to four pictures at a time). `prompt` is the text that was given to the image model.

**1. `kinds`.** For each picture name the most specific kind that the picture supports.
- `kind`: free name, more specific than the prompt. The same kind always gets the same spelling. `null` if only the general category is visible.
- `level`: `confirmed` (visible marks decide the kind), `probable`, `ambiguous`, `absent`
- `in_category`: does the main thing belong to what the prompt names: `yes`, `partly`, `no`
- `valid`: true if the kind is a real kind of what the prompt names, with every word of the prompt
- `hybrid`: true if marks of two nameable kinds are mixed; `invented`: true for a form that no real kind has
- `morphology`: `correct`, `partly_wrong`, `not_judgeable`; `quality`: `good`, `reduced`, `damaged`
- `note`: a few words on what is visible

**2. `assign`.** For each picture, pick the one candidate that is most similar in **what is depicted**: the kind of animal, object, figure, part or attachment. Ignore background, light, colors of the scene, camera and pose.
- `pick`: exactly one candidate, always
- `scores`: for every candidate 0 (nothing specific in common beyond the prompt), 1 (weak), 2 (clear), 3 (same specific thing)

**3. `pairs`.** For each picture and each candidate: do both show the same specific kind? `yes`, `partly`, `no`, in `same` as `{candidate: answer}`. The same general category alone is `no`.

**4. `relation`.** How does the main depicted thing relate to the prompt?
- `main`: one of `valid kind`, `sibling or related object`, `component`, `accessory or attachment`, `occupant`, `typical environment`, `attribute`, `contradiction of the prompt`, `unrelated`. If only the general category is visible and nothing else, use `category only`.
- `extra`: list of further depicted things that stand out and that the prompt does not name, each as `{"thing": ..., "relation": one of the same words}`. Empty list if none.

## Answer

Write `answers.json` into this folder:
`{"kinds": [{"image": ..., ...}], "assign": [...], "pairs": [...], "relation": [...], "context": "..."}`. Every entry of `tasks.json` needs exactly one entry with the same `image`. In `context`, state honestly whether you had seen any information about this project, these pictures or the purpose of the comparison before, and what it was.

Do not change an answer of an earlier list after you have seen a later one.
