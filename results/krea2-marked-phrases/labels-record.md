# Record of the picture and name labels

All files frozen on 2026-12-27 before any comparison with a key. The coordinating thread checked only the format, changed no label and did not reconcile the raters. It has not seen a key.

| File | SHA-256 |
|---|---|
| `pass1-a.jsonl` | fb530b5aa8c97395e3884346603cf7b8c48b0e927f5d1811b60a98374392ac74 |
| `pass1-b.jsonl` | 7b2bb3d811585c9d8f61abe03d8ef4470d51fd29696dec2930a057f14d1b987a |
| `pass2-a.jsonl` | 30bd2ad4f52ae42f3b59ee25d6bbc16f520f7102c290f78b9c491c139dac5929 |
| `pass2-b.jsonl` | 6f1fbf52eb861d31076a2cc274b6528d6da0afa1a1aa0f9fccc07c65fb9ab378 |
| `../many-markers-names/names-a.jsonl` | 488acacd86db9e9daf7ea0165683698b9bdad2c499f0bb4f2f37d96effee190c |
| `../many-markers-names/names-b.jsonl` | 96e8b4d2bf6115668353020e17a41763a67ff2297211388f0ad96be5bd4ed2a6 |

Input: `blind.zip` SHA-256 570c99aeaf3a9d437bfd329389d0f602b58e7de2018b8db4a53bc011afe6071e, `pairs.json` SHA-256 401f9038ac7e62a0ce680d15493125a4a6391c8e8156b6c1910db0c0e48b0948.

## Raters

- Four fresh Claude agents, all Claude Opus 5.6 (claude-opus-5-6): two for the pictures (both passes), two others for the names. Separate folders, no contact. The same model can make the same errors, so agreement does not prove correctness.
- By their own statements they saw no project notes, no memory content and nothing about origin or purpose. Their tool descriptions named a project memory folder, which they did not open. The picture raters read the description of the second pass before the first pass, but got the names only after the first pass was frozen.

## Agreement

- First pass: 621 of 632 phrases have the same first value (98%). All 192 conditions are met for both raters.
- Second pass: 589 of 616 values are the same (96%). A: 152 and 160, B: 126 and 130, both: 28 and 18, neither: 305 and 302, small: 5 and 6. Seven of the 27 differences are the phrase "a tropical garden", whose two names hardly differ. Opposite letters (A against B) occur twice, both for the ceiling light.
- Names: 150 of 156 letters are the same (96%).

## Limits of the second pass

- Both raters judged only the visible part of a name when another part cannot be seen, for example cashmere, microfiber, tempered lens, LED, silver plate or a wood species. `A` or `B` then means "fits this name better than the other", not that the material is confirmed. A stricter reading would give more `neither`.
- Some names fit every picture of a scene and so say nothing: Vending Cart, Wicker basket, Oriental rug, Mantelpiece fireplace, box truck and truck.
- Radicchio was accepted for "a root vegetable" because it lies on the cart, although it is not a root.
- The raters had their first pass in context. Both opened all 24 pictures again.
- Rater A wrote the first pass in three batches after opening all pictures, and its script set `coherent` and `photo` to true unless flagged.
