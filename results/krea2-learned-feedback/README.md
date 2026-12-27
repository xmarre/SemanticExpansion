# Data of the text check

| File | Content |
|---|---|
| `sample.json` | 150 sampled relations: category, narrower request, name, all answers to the request |
| `read.json` | Reading of these relations by the fixed questions, and the count of the lists. `only_a_setting` marks requests that only add a place. It is no criterion |
| `wrong-names.txt` | The names of the 60 read lists that were counted as wrong |
| `summary.json` | Counts of the audit, the verdict and the compared signals |

Verdict: `supervision.accept`. Signals: `python -m semantic_expansion.slots.text_review`.
