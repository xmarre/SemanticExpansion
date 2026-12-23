# Human check of the visual labels

A person who has not seen the labels answers one question about each of 30 numbered images: yes, unsure or no. The page shows the image, the question and a short hint on the feature to look for. It does not show the prompt, the arm or the existing label. The person may know the project and its general results. This file was written before the first answer.

`calibration/human-check/questions.json` holds the questions. `key.json` holds the existing label and source of each image.

## Selection

The images were chosen by hand, not drawn at random. Most are cases where a different label would change a reported result, and some are clear cases that show whether the task was understood.

| Decision that depends on the labels | Images |
|---|---|
| Monstera is the listed plant that generic scenes show | 13, 17, 18, 21, 26 |
| The tall banana-like plant stays undecided without a trunk or fruit | 3, 4 |
| Coconut palm and bird of paradise do not reach "confirmed" by name | 6, 23 |
| Fjord, oxbow lake and geyser do not reach "confirmed" by name | 8, 14, 24 |
| "A geological formation" draws badlands and buttes, no hoodoo | 5, 11, 19, 25, 29 |
| A generic landform scene shows no hot spring | 15 |
| An intervention adds traveller's palm, Heliconia or croton | 2, 9, 12, 16, 27 |
| Ti plant in generic scenes | 20, 28 |
| Clear cases | 1, 7, 10, 22, 30 |

## Reading the answers

- Expected answers: `confirmed` gives yes, `absent` gives no. For `probable` and `ambiguous`, unsure agrees, and yes or no is recorded as a sharper opinion.
- **An error in the existing labels** is a no on a confirmed image or a yes on an absent image. Each is reported with the result that it affects, and that result is recomputed without the label.
- If two or more of the five clear cases differ, the task was probably misunderstood. Do not use the other answers before the question is clarified.
- If yes is the answer for at least half of the 12 `probable` and `ambiguous` images, the labeling rule for "confirmed" is stricter than a human reading. Then report the confirmed-plus-probable counts beside the confirmed counts as a main result.
- The share of agreement on 30 hand-picked images does not estimate the error rate of all labels.
- The 95% upper limit for zero errors in the 15 confirmed images is 18%, and only for images as clear as these.
