# Prompts with many markers

`run.py` measures `krea2_semantic_expand.py` of ComfyUI-ScaleLockedResidualDiffusion PR 35 on the real encoder and draws the
pictures of `experiments/marked-phrases.json`.

State: the part `failures` is done (84.3 s on the host clock, no pictures). The parts `speed` and `images` have run only with
a small random model on the CPU, which tests the script and not the quality of names or pictures.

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

## Remaining measurement

`python run.py all` measures the speed at 1 to 51 markers and then draws the 24 pictures. It checks that the GPU is idle,
continues after a stop with what is missing, stops itself at the limit, and counts all runs against `--account`.
