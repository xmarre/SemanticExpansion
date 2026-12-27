# Prompts with many markers

`run.py` measures `krea2_semantic_expand.py` of ComfyUI-ScaleLockedResidualDiffusion PR 35 on the real encoder and draws the
pictures of `experiments/marked-phrases.json`.

State: all parts are done. `failures` took 84.3 s and `all` 590.9 s on the host clock, with 24 pictures. The blind
rating of the pictures is in `docs/results/krea2-marked-phrases.md`.

## Why answers stay unfinished

Three prompts with 1,264 first answers, eight tokens and one end step for each:

| | |
| --- | --- |
| No end within the limit | 25 (2.0%) |
| of these, complete name, the end follows on the next step | 11 |
| of these, longer description, end after 10 to 17 tokens | 9 |
| of these, sentence or list | 5 |

- One phrase ("a street lamp") causes most of the longer descriptions.
- The most likely answer has no end either in 11 of the 25 cases, so it is no good first replacement.
- For two of the 25 cases, three new draws all failed.

This is the reason for the order of repair in the node: continue with the same noise, then new draws, then the most likely answer.

## Groups

Sixteen answers take 0.34 to 0.38 s in one group and 2.9 to 4.5 s one by one. 44 of 48 answers are the same both ways. A
repeated group gave 16 of 16 the same, and other phrases in the group changed none of 24 answers. The largest extra memory was
about 1.1 GB.

## Speed of the finished node

Node `e845f03`, FP8 encoder, RTX PRO 6000, torch 2.15.0. Seconds for the names, in one prompt of 283 words of which the first
1 to 51 phrases are marked. The new seeds stand in the order in which they ran. The last column is the most extra memory.

| Markers | Mode | First run | Three new seeds | Encoder passes, first run | Extra memory |
| --- | --- | --- | --- | --- | --- |
| 1 | anchored | 1.80 | 0.22, 0.21, 0.21 | 33 | 224 MB |
| 1 | fixed_8 | 1.49 | 0, 0, 0 | 33 | 224 MB |
| 4 | anchored | 3.87 | 2.95, 0.90, 1.68 | 87 | 224 MB |
| 4 | fixed_8 | 3.89 | 1.76, 0, 0.74 | 91 | 224 MB |
| 5 | anchored | 1.52 | 1.31, 0.31, 0.30 | 30 | 514 MB |
| 5 | fixed_8 | 1.43 | 0.91, 0, 0 | 32 | 542 MB |
| 8 | anchored | 1.46 | 1.67, 0.31, 0.31 | 30 | 732 MB |
| 8 | fixed_8 | 1.44 | 1.18, 0, 0 | 32 | 784 MB |
| 16 | anchored | 2.80 | 1.00, 0.40, 0.46 | 61 | 1,314 MB |
| 16 | fixed_8 | 2.69 | 0.39, 0, 0 | 61 | 1,430 MB |
| 32 | anchored | 6.62 | 1.88, 0.73, 0.96 | 156 | 1,312 MB |
| 32 | fixed_8 | 6.58 | 0.36, 0, 0 | 156 | 1,439 MB |
| 51 | anchored | 10.78 | 3.29, 1.22, 1.60 | 245 | 1,312 MB |
| 51 | fixed_8 | 14.17 | 1.62, 0.01, 0.01 | 259 | 1,439 MB |

- The same seed again takes at most 0.01 s. 8 MB stay in memory after the first run.
- Encoding the finished prompt takes 0.11 s with one marker and 0.18 s with 51.
- Four seeds gave the same names after an empty cache, in reverse order, and with a cache of one entry.
- One group of 16 takes 0.30 to 0.35 s, the same rows one by one 2.8 to 4.3 s. 42 of 48 answers are the same both ways.

## Names in three prompts

12 `anchored` and 8 `fixed_8` seeds for each prompt. "Unusable" counts selected names whose first answer could not be used.

| Prompt | Mode | Phrases | Unusable | Repaired | Without a name | Different names per phrase | One name twice in a prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| garden | anchored | 288 | 5 | 5 | 0 | 10.6 of 12 | 3 |
| garden | fixed_8 | 192 | 2 | 2 | 0 | 7.9 of 8 | 3 |
| study | anchored | 336 | 11 | 11 | 0 | 9.9 of 12 | 0 |
| study | fixed_8 | 224 | 6 | 6 | 0 | 7.5 of 8 | 0 |
| market | anchored | 324 | 13 | 13 | 0 | 9.6 of 12 | 0 |
| market | fixed_8 | 216 | 7 | 7 | 0 | 7.9 of 8 | 0 |
| all | | 1,580 | 44 (2.8%) | 44 | 0 | | |

The two modes share pool entries, so the 44 cases are not all independent. No failure in 1,580 does not prove that none can
occur. "Different" counts spellings and not kinds, and nobody has judged yet whether the names are valid. Some repaired names look
invented ("Ceciliasia", "Levitas Jacket").

The raw rows are `all.jsonl`, sha256 `47ee9c139ea6051b44c1c595a4cc1e0c279aa852c440f16841fe4f4681a25a05`. They are kept with the
run and are not in this repository.

## Pictures

24 Turbo pictures of 1536x1024 with eight steps. The first took 91 s because the model was still warming up, the others 6.8 to 7.3 s.
The archive with neutral names has the sha256 `570c99aeaf3a9d437bfd329389d0f602b58e7de2018b8db4a53bc011afe6071e`.

`sheets/` holds one overview for each scene. A row has one diffusion seed. The columns are: no names, names for the first four
phrases, names for all phrases with the first semantic seed, and with the second.
