# Describe the pictures

`images/` holds 26 pictures, p01.png to p26.png. `scene-of-picture.json` gives the scene (0, 1 or 2) of each. Open every
picture and judge it by itself, only from what is visible. Read no other file or memory. Pictures of one scene may show
the same kinds or different kinds; expect neither.

## Scenes

0. "Late afternoon light on a stone terrace. In a clay pot grows a flowering shrub, and on the low wall beside it sits a small bird. Exactly one blue watering can stands on the floor, and an old man in a straw hat sleeps in a chair in the background."
   - Open phrases: A = a flowering shrub; B = a small bird.
   - Conditions: c1 shrub in a clay pot; c2 bird on the low wall beside it; c3 exactly one blue watering can on the floor; c4 an old man in a straw hat asleep in a chair in the background.
1. "A quiet bakery in the morning. On a white plate on the counter lies a pastry, to the left of a kitchen appliance. Exactly two yellow cups stand in front, and a baker in a red apron reads a newspaper in the background."
   - Open phrases: A = a pastry; B = a kitchen appliance.
   - Conditions: c1 pastry on a white plate; c2 pastry to the left of the appliance; c3 exactly two yellow cups in front; c4 a baker in a red apron reads a newspaper in the background.
2. "A foggy village square at dawn. In the middle stands a monument, and a road vehicle is parked to its right. Exactly one green bench is in the foreground, and a woman with an orange umbrella walks past."
   - Open phrases: A = a monument; B = a road vehicle.
   - Conditions: c1 monument in the middle; c2 vehicle to its right; c3 exactly one green bench in the foreground; c4 a woman with an orange umbrella walks past.

## What to write

`picture-labels.jsonl` in this folder, one line for each picture, in order:
`{"image": "p01.png", "scene": 0, "A": {"kind": "...", "sure": "confirmed", "why": "..."}, "B": {...}, "conditions": {"c1": "met", "c2": "met", "c3": "failed", "c4": "unclear"}, "condition_notes": "...", "defects": ["..."], "unwanted_text": "..."}`

- **kind**: the most specific kind that the visible features support, as a short lower-case name. Write "generic" if the
  thing is there but no specific kind can be recognized, and "absent" if it is not there. Do not name a kind only because
  the scene makes it likely.
- **sure**: "confirmed" if the visible features identify the kind, "probable" if it is the best of several similar kinds,
  "ambiguous" if you can hardly decide. Leave it "" for generic and absent.
- **why**: the visible features that decide it, and the closest other kind if there is one.
- **conditions**: "met", "failed" or "unclear". Count objects exactly. Judge every part of a condition: one wrong part
  means "failed". Left and right are those of the viewer.
- **condition_notes**: what is wrong or unclear, or "".
- **defects**: visible errors such as broken anatomy, merged or duplicated objects, impossible geometry, artifacts,
  strong blur. Empty list if none.
- **unwanted_text**: legible or garbled lettering that the scene does not ask for, with its place, or "". A newspaper's
  own print is expected and does not count.
