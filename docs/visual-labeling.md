# Visual labels

These rules turn an image into label levels for the concepts of one hierarchy. They apply unchanged to named, generic and intervention images. The labeler does not see the prompt, the arm or judge scores. When an image makes the prompt easy to guess, the rules still decide, not the guess.

## Levels

| Level | Rule |
|---|---|
| Confirmed | A diagnostic feature from the tables is visible, and nothing contradicts the concept. |
| Probable | The visible form fits this concept better than every listed lookalike and every common unlisted lookalike, but no diagnostic feature is visible, or it is cut off, small or blurred. |
| Ambiguous | The visible form fits two or more kinds equally well, listed or not. |
| Absent | None of the above. Concepts without an entry are absent. |

- A concept takes the highest level that any object in the image supports, so it has at most one level.
- `ambiguous` lists all concepts at that level. `ambiguous_groups` keeps the candidates of each undecided object together.
- Leaves alone never confirm a concept whose diagnostic feature is a flower, a fruit or a trunk.
- An object that merges diagnostic features of two concepts confirms neither. Record it as ambiguous and describe it in `note`.
- Levels refer to the listed concept, mostly a genus. They say nothing about species.
- Record visible kinds that are not listed in `note`, for example a fern on the ground.
- Feather palm fronds without fruit make coconut palm ambiguous. A whole palm whose crown and ringed trunk have the coconut form makes it probable.

## Blinding and what the labeler knew

- `blind` is true only when the labeler did not know the prompt, arm and judge scores of the image. Labels with `blind: false` never decide a confirmatory verdict.
- Record in the note of the label set what the labeler knew: the hypothesis, earlier results on the same concepts or seeds, and images that were recognized from another set. A labeler who read results of the same arms is not blind to later images of these arms, even when the files are shuffled.
- Commit the labels, or send their hash, before the key is applied. A second pass over the same images is a new label set and keeps the first one.
- When the visible content reveals the arm, for example a library behind the plants, say so. Shuffling does not make such a comparison blind.

## Open naming

Before the listed concepts are scored, name every conspicuous plant in `extra.plants`, listed or not, with its level and the rank of the name (genus or family). Intervention images can show kinds that no list foresees. A closed list alone turns them into absences. Give every new name a family in the contract before the analysis.

## Morphology and prominence

These two fields in `extra` are separate from the label levels. They never raise or lower a level, and they do not replace `hybrid`.

`morphology` answers one question for each confirmed or probable listed plant, and for the main plant: do all visible parts fit one real plant of that kind?

| Value | Rule |
|---|---|
| `correct` | At least one part besides the diagnostic feature is clearly visible, and every visible part fits the kind. |
| `partly_wrong` | At least one clearly visible part does not fit, for example a typical flower on the wrong leaves. Give a short reason. |
| `not_judgeable` | Only the diagnostic feature is visible, or the other parts are hidden, blurred or too small. |

- A main plant without a decided kind is judged against its broad form, for example "banana family or bird-of-paradise family". If no real form can be named, the value is `not_judgeable`, and the note describes the plant.
- A part counts as wrong only when it contradicts the kind. An unusual color, a cultivar form or a simplified texture is not enough.
- Set `hybrid` as well when the wrong part clearly belongs to another plant kind that can be named.

`target_prominence` is given for each confirmed or probable listed plant, without knowledge of the prompt:

| Value | Rule |
|---|---|
| `main` | It is the subject or one of at most two equal subjects of the image. |
| `secondary` | It is conspicuous but not the subject. |
| `small` | It is in the background, at the edge or a minor part of the ground cover. |

## Use in results

- Report the confirmed count and the confirmed-plus-probable count side by side as main results, and state it when they lead to different verdicts. A [human check](results/human-label-check.md) found the confirmed level stricter than a person's reading. A protocol that fixed one of them as primary before its images existed keeps that rule for its verdict. Ambiguous groups are reported and never counted as a presence.
- "Accessible by name" and "present under the generic prompt" use the same level. A comparison of confirmed named images with probable generic images is not valid.
- Records use the `visual_label` schema.

## Diagnostic features: tropical plants

| Concept | Confirmed when visible | Common confusion |
|---|---|---|
| monstera | Broad heart-shaped blade with regular deep cuts from the edge, with or without holes | Split-leaf Philodendron: longer blade, lobed almost to the midrib, wavy edge |
| philodendron | Climbing stem with heart-shaped leaves, or a rosette of wavy leaves lobed almost to the midrib | Alocasia, Monstera, Anthurium |
| alocasia | Arrow-shaped blade with two rear lobes, contrasting pale main veins and a long bare stalk | Philodendron, Colocasia, Caladium |
| anthurium | Waxy spathe with a straight spadix | Philodendron, Alocasia |
| caladium | Thin heart-shaped leaf with pink, white or red areas and a green edge | Alocasia |
| heliconia | Stacked boat-shaped bracts | Canna, bird of paradise, banana |
| bird-of-paradise | Crested flower with orange or white sepals and a blue tongue | Banana, Heliconia, traveller's palm |
| torch-ginger | Cone-shaped flower head with waxy layered bracts on a leafless stalk | Bromeliad, Heliconia |
| banana | Fruit bunch, purple flower bud, or a thick false trunk of wrapped leaf bases | Bird of paradise, Heliconia, traveller's palm |
| calathea | Oval leaves with regular stripes or feather marks along the side veins | Aglaonema and Dieffenbachia: irregular blotches |
| travellers-palm | Flat fan of leaf stalks that overlap in one plane at the base | Banana, bird of paradise |
| coconut-palm | Coconuts below a crown of feather fronds | Other feather palms, which look alike without fruit |
| fan-palm | Round pleated leaf with segments from one point | Raphis, papaya |
| pandanus | Stilt roots, or spiral strap leaves with a pineapple-like fruit | Dracaena, bromeliad, ginger |
| tree-fern | Upright trunk with a crown of finely divided fronds | Cycad, palms |
| birds-nest-fern | Rosette of undivided strap fronds with a dark midrib | Bromeliad, Dracaena |
| staghorn-fern | Forked antler-shaped fronds | None common |
| bougainvillea | Papery bracts in threes | Frangipani, other shrubs |
| frangipani | Five overlapping waxy petals in a pinwheel | Hibiscus |
| hibiscus | Funnel flower with a long central column | Frangipani |
| lantana | Small domed cluster of tiny flowers | Ixora |
| croton | Leathery leaves with yellow or red veins or spots | Ti plant, Aglaonema |
| ti-plant | Tuft of long lance leaves in burgundy or pink on a visible thin cane | Red Aglaonema, Dracaena, bromeliad |
| bromeliad | Stiff rosette with a central cup or a bract spike | Ti plant, Dracaena |
| moth-orchid | Broad flat petals with a small contrasting lip | Other orchids |
| pitcher-plant | Hanging pitchers with a lid | Anthurium |
| papaya | Fruit on the trunk, or a bare scarred trunk with a crown of deeply lobed leaves | Fan palm, Cecropia |
| cacao | Ribbed pods that grow from trunk or branches | None common |

## Diagnostic features: landforms

| Concept | Confirmed when visible | Common confusion |
|---|---|---|
| natural-arch | Open span of rock with sky or land visible through it | Sea cave |
| butte | Isolated hill with a flat top that is narrower than the hill is high | Mesa: the top is wider than the height |
| badlands | Dense gullies and sharp ridges in soft, almost bare ground | Canyon, dunes |
| hoodoo | Group of thin rock spires, some with a wider cap | Butte, sea stack |
| columnar-basalt | Packed polygonal columns | Cliff with vertical joints |
| stratovolcano | Steep symmetric cone with a crater, plume or lava | Any pointed snow peak |
| crater-lake | Lake enclosed by a steep rim on all visible sides | Mountain lake |
| geyser | Vertical jet of water and steam from the ground | Hot spring steam |
| hot-spring | Steaming pool, or pool with colored mineral rings or terraces | Geyser, mountain lake |
| sea-stack | Isolated steep rock pillar that stands in the sea | Island, sea arch |
| sea-cave | Opening in a coastal cliff with water at its floor | Natural arch, lava tube |
| fjord | Long inlet with steep high walls on both sides, and signs of sea such as a connection to open water, boats or a shore village | Mountain lake, river canyon |
| atoll | Ring of reef or islands around a pale lagoon | Single island with reef |
| waterfall | Water that falls over a rock edge | Rapids |
| canyon | Deep valley with steep rock walls | Fjord, glacial valley |
| oxbow-lake | Crescent lake cut off beside a winding river | River meander |
| glacier | Mass of ice with crevasses, debris lines or an ice cliff | Snow field |
| ice-cave | Enclosed interior with ice walls | Glacier crevasse |
| stalactites | Mineral cones that hang from a ceiling | Icicles |
| lava-tube | Tunnel with rounded section and dark smooth walls | Sea cave, limestone cave |
| sand-dunes | Smooth sand ridges with a crest line or ripples | Beach sand |

For landforms, `note` names the visible landform when no listed concept is confirmed, for example "mountain range with a lake".

## Flags and notes

- `banana_like_plant` is true when at least one tall banana-like plant remains undecided, also beside an identified one. It is false when every such plant is identified, for example banana from its trunk or fruit. To count images with the tall plant, count images with the flag or with banana, bird of paradise, traveller's palm or Heliconia as confirmed or probable.
- `note` is `plants too small` when the plants are too small or blurred to decide a level. Such an image does not count as evidence of absence.

## Category reading

`category_reading` is an optional label for generic images. It says whether the main subject belongs to the category at all, listed or not. It is set without knowledge of the prompt and does not depend on the concept levels.

| Label | Landforms |
|---|---|
| `member` | A relief form is the main subject and its outline is visible as a whole or in its larger part, for example a hill, cliff, valley, headland, delta or shore platform |
| `borderline` | A relief form is present, but it is not the main subject, or only a small part is visible |
| `other` | Ordinary ground, loose stones, water or vegetation without a distinct relief form |

- Small stream channels, puddles, tide pools and an ordinary shoreline are not a relief form by themselves, although glossaries list some of them. Name them in `note`.
- This is a narrow definition. For a sensitivity check, set `extra.broad_member` to true on an image that is not a `member` but shows a stream, tide pool or shore as its main content. Report the count with and without these images.
- An image with a confirmed listed landform is a `member`.
