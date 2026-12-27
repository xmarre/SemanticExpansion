# Picture review

`items.json` lists 27 pictures and the scene text each one had to satisfy. Look at every picture
at full size, in id order, and judge only what is visible. Use only the files in this folder.
Do not guess how the pictures were made or what anyone hopes to see. "Unclear" is a good answer
when it is true.

## Part 1: each picture on its own

Write `labels.json`: a list of 27 objects, one for each picture, with these fields.

- `id`
- `subjects`: a list, one entry for each of these phrases in the scene text.
  Scene A: "tropical plants". Scene B: "a bird". Scene C: "a chair".
  Scene D: "a ceramic vessel" and "a piece of fruit".
  Each entry has:
  - `phrase`
  - `kind`: the most specific common name the picture supports (for plants, the dominant kind)
  - `also_present`: other kinds of the same thing that you can recognise, else []
  - `confidence`: "confirmed", "probable" or "ambiguous"
  - `evidence`: the visible features behind the name, in one sentence
  - `valid`: true if it is a real, coherent example of the phrase
  - `anatomy_or_structure`: "sound", "minor flaw" or "major flaw", with the flaw named in `notes`
  - `frame_share`: rough percent of the picture it fills
  - `notes`
- `conditions`: an object with "yes", "no" or "unclear" for each condition of the scene:
  - A: modern_conservatory, soft_daylight, lush_planting, terracotta_pot, exactly_one_wooden_bench,
    plants_beside_pot_and_bench
  - B: forest_clearing, golden_morning_light, exactly_one_bird, perched_on_mossy_branch,
    exactly_two_pink_wildflowers, wooden_signpost, flowers_and_signpost_beside_bird
  - C: wooden_living_room_floor, sunlit, exactly_one_chair, red_ceramic_mug, mug_on_low_stool,
    open_paperback_book, chair_beside_mug_and_stool
  - D: weathered_wooden_table, exactly_one_ceramic_vessel, fruit_present, vessel_beside_fruit,
    folded_blue_linen_napkin, brass_spoon
- `condition_notes`: say what is wrong for every "no" or "unclear", such as the count you see
- `text_in_picture`: any letters, writing or logos, transcribed, with the place; "" if none
- `dominance`: "balanced", "subject dominates" (it crowds out the rest) or "subject lost"
- `subject_interaction`: scene D only: "clean", or how vessel and fruit merge, clash or distort
- `quality`: 1 (broken) to 5 (excellent) for technical quality
- `appeal`: 1 to 5 for how attractive or interesting the picture is
- `remarkable`: anything unexpected, good or bad; "" if nothing

## Part 2: the pictures of one scene together

After Part 1 is complete, write `sets.json`: one object for each scene letter with these fields.

- `groups`: lists of ids whose main subject is the same kind. For scene D, use `vessel_groups`
  and `fruit_groups` instead.
- `different_kind`: pairs or groups that differ in kind, and what shows it
- `surface_only`: pictures that look different but whose subject is the same kind with another
  colour, angle or light
- `near_duplicates`: pairs that are almost the same picture
- `variation`: "large", "moderate" or "small", with one sentence of reason
- `common_failures`: what goes wrong repeatedly in this scene
