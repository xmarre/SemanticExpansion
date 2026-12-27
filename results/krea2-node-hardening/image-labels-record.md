# Record of the image labels

- Labels: `image-labels.jsonl`, SHA-256 47d0704a20363b651035aa8eb4aeb1493a2f0ad3906cf7ee548eb9f2ed18fe83. Frozen on 2026-12-26 before any comparison with the key.
- Rules given to the rater: `image-labels-instructions.md`, SHA-256 1632d3db86cc796a7dc898611547508a3857200a8c8a3f4b887188bd95dffda1.
- Input: `node-images.zip`, SHA-256 175ed8211cfbe956b731d95d7f1f7ba19bcd1b5ad359a062aae679d750fe8d19, 26 pictures.
- Preparation: random order over the whole set, neutral names p01 to p26, metadata removed. The two 2048x2048 pictures (p10, p21) were scaled to 1024x1024, so defects visible only at full size are not covered. Key: `image-labels-key.json`, SHA-256 6cc027f38f22a1a20eb9a094b96106c8f5dfe7d8ac6c51fbbc12aaf8ce80395e.
- Rater: one fresh Claude agent, not the rater of the names, one pass. It inherits the model of the coordinating thread (Claude Opus 5.6). No second rater.
- What it saw: the pictures, the scene number of each, the prompts, open phrases and conditions. It reports no project notes, no memory content and nothing about origin or purpose. Its tool descriptions named a project memory folder, which it reports it did not open. This is the rater's own statement.
- Totals: phrase A 12 confirmed, 8 probable, 3 ambiguous, 3 generic. Phrase B 15 confirmed, 2 probable, 7 ambiguous, 2 generic. Conditions: 95 met, 7 failed, 2 unclear of 104.
- All 7 failures are "pastry to the left of the appliance", in 7 of the 8 pictures of scene 1 (all but p01). After the freeze the coordinating thread looked at these 8 pictures and agrees. It changed no label.
- Lenient readings: "reads a newspaper" counts as met although the frame cuts off the baker's eyes or head in p01, p07, p09, p18, p19 and p20. "Asleep" is judged from posture and out-of-focus faces; p13 and p21 are unclear. "Parked" was not a listed condition; p05 and p10 show a bus with its headlights on, p10 also a driver.
- p17 shows two vehicles, a motorcycle (labelled) and an off-road vehicle. p03 has lettering on the monument that reads about "TIME CAPSULE MONUMENT", which the rater could read.
