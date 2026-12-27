# Judge scores for the second Krea 2 gap check

The calibrated judge (`siglip2-so400m14-384`, rule unchanged) scored 80 Krea 2
Turbo images: 24 generic landform images, 32 images that name one of 16
landforms, and 24 generic tropical-plant images with a second wording. Labels
were fixed before the scores were read.

- Labels: `results/krea2-second-gap-check/blind_labels.jsonl`
- Scores: `results/krea2-second-gap-check/judge_scores.jsonl` (highest raw score
  of each concept over the whole image and four corner crops)

## Named landforms against generic images

For all 16 landforms, both named images score above all 24 generic images. The
smallest margin is 2.3 (fjord), the largest 12.3 (lava tube).

The score margin shows that the name moves the image toward the concept. It does
not show that the landform is drawn correctly. Geyser and oxbow lake have margins
of 3.9, but neither has a confirmed label:

| Landform | Lower named score minus highest generic score | Judge names it | Confirmed label |
| --- | --- | --- | --- |
| geyser | 3.9 | 0 of 2 | 0 of 2 |
| oxbow-lake | 3.9 | 0 of 2 | 0 of 2 |
| fjord | 2.3 | 2 of 2 | 0 of 2 |
| butte | 4.5 | 0 of 2 | 2 of 2 |
| glacier | 8.1 | 1 of 2 | 2 of 2 |
| the other 11 | 3.1 to 12.3 | 22 of 22 | 22 of 22 |

In total the judge names the target in 25 of 32 images and the labels confirm it
in 26 of 32.

## Generic images

The judge names a landform in 8 of 24 generic landform images: hot spring in 5,
fjord in 2, sea cave in 1. The labels support only the sea cave, at the probable
level. The other seven images show small streams, pools and rocky shores. On this
kind of image the judge's verdict is therefore not usable as evidence of
coverage: 7 of 24 images get an unsupported name, against a wrong-name rate of
0.00 in calibration. Calibration photos show one clear landform each, so they do
not contain this case.

In the 24 generic plant images the judge names a plant in 4: banana (confirmed
by label), ti plant twice (one confirmed, one probable) and croton (ambiguous).

## Consequence

- Use visual labels for coverage in generic images, for landforms and plants.
- Use the raw score of one concept, compared between arms at equal seeds, as a
  sensitive measure of whether an intervention moves the image toward it.
- Do not report a score margin as successful rendering without a label.

## Limits

Two images per named landform, one image model, one wording for landforms. The
labeler is a model and knew the design, but not the prompt of each image.
