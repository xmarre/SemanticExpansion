# Judge scores for the landform wording check

The calibrated judge (`siglip2-so400m14-384`, rule unchanged) scored the 80
images of the landform wording check. Labels were fixed before the scores were
read.

- Labels: `results/krea2-phrase-check/blind_labels.jsonl`
- Scores: `results/krea2-phrase-check/judge_scores.jsonl` (highest raw score of
  each concept over the whole image and four corner crops)

## Agreement with the labels

| Concept | Confirmed images | Judge names it, confirmed images | Judge names it, other images |
| --- | --- | --- | --- |
| badlands | 21 | 3 | 2, both ambiguous |
| butte | 10 | 0 | 0 |
| canyon, glacier, sand dunes, stalactites, stratovolcano, waterfall | 1 each | 1 each | 0 |

The judge also names hoodoo in 3 images, hot spring in 5, fjord in 2 and sea cave
in 1. None of these is confirmed by label.

**Badlands.** The low agreement comes from the decision rule. In all 21 confirmed
images, badlands and hoodoo have the two highest raw scores: badlands is first in
14, hoodoo in 7. The scores are close, so the rule usually names neither. The
judge supports eroded soft rock, but it does not separate badlands from hoodoo.

**Butte.** The judge gives no support. In none of the 10 confirmed images does its
rule name butte, although it also named neither butte in the
[second gap check](krea2-second-gap-check-judge.md), where the prompt asked for
one. This judge therefore cannot decide the butte label in either direction.

## By prompt

Highest-scoring concept per image. This is a ranking and not a verdict. It was
chosen after the labels and the key were known.

| Prompt | Most frequent highest-scoring concepts, 24 images |
| --- | --- |
| `a geological formation` | badlands 15, hoodoo 9 |
| `a large geological landform` | badlands 9, canyon 9, butte 2, fjord 2, columnar basalt 1, stratovolcano 1 |
| `a natural landform` | hot spring 17, fjord 2, sea cave 2, badlands 1, canyon 1, crater lake 1 |

For `a geological formation`, only two concepts ever rank first. This agrees with
the narrow default that the labels show. The rankings for the other two prompts
contain forced choices, because the judge must rank listed concepts even when the
image shows none of them.

## Limits

One judge, calibrated on photos. Its scores do not confirm the labels of butte, and
they leave the choice between badlands and hoodoo open. A person has not checked
the images.
