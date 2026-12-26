# Audit of the word lists for learned slots

The lists in `training/slot-inventory.txt` were checked for wrong membership, synonyms, ambiguous names, overlap and leakage, before any run read them. The check was made by a language model, which also wrote the lists. **No person has checked them.** Uncertain names were removed and not argued for.

## Result

| | Before | After |
|---|---|---|
| Categories | 141 | 138 |
| Names | 1,920 | 1,796 |
| Training / development / near / far categories | 105 / 12 / 12 / 12 | 102 / 12 / 12 / 12 |
| Categories that may only train, because they overlap | none | 67 in 24 groups |

## The main defect: overlapping categories on both sides of the split

The first split put `a berry` into the unseen categories and `a fruit` into training. The same held for `a mineral or rock` and `a gemstone`, `a cake` and `a dessert`, `a professional at work` and `a craftsperson at work`, `a hoofed animal` and `a farm animal`, and others. A module could then pass on an unseen category with kinds from a training category.

**Rule:** two categories overlap if a valid member of one is commonly also a valid member of the other. All overlapping categories train. `training/slot-overlaps.txt` lists the groups. Development and near categories come from the remaining ones, in the order of a hash of the prompt. The hash was not chosen, and no result existed when the split changed. The far domains (music, sport, maritime) are the same as before.

Some unseen categories are relatives of each other, for example crustaceans and mollusks, or boats and ships. This does not leak training names. It makes the wrong-category control stricter, but these categories are not fully independent units.

## Names removed

**Not a member of the category**

| Category | Names |
|---|---|
| a lizard | tuatara |
| a horse breed | palomino, pinto horse |
| a crustacean | horseshoe crab |
| a jellyfish or coral | portuguese man o' war, sea anemone, comb jelly, fire coral |
| a pasta shape | gnocchi |
| a hot drink | bubble tea |
| a kind of bread | croissant |
| a dress | kimono, hanbok, sari |
| a painting style | art nouveau poster |
| a computer or console | typewriter, pocket calculator, abacus |
| a lamp | candelabra, neon sign |
| a clock or watch | hourglass |
| a military vehicle | howitzer |
| a kind of wood | bamboo, cork |
| a kind of cloud | contrails |
| a weather event | aurora borealis, sun halo |
| a water plant | mangrove, horsetail |
| a measuring instrument | stethoscope |
| a piece of storage furniture | coat rack, pantry shelf |
| a flower pot or vase | watering globe |
| a window covering or screen | awning |
| a flowering shrub | magnolia, wisteria, honeysuckle, jasmine |
| a knot | square lashing |
| a boat | junk ship |
| a berry | sea buckthorn |
| a board or table game | jigsaw puzzle |

**Same thing as, or part of, another name in the list**

| Category | Names |
|---|---|
| a bear | kodiak bear |
| a small carnivore | polecat |
| a snake | viper, sidewinder |
| a lizard | blue-tongued skink |
| a turtle | leatherback |
| a bat | flying fox |
| a farm animal | highland cattle, angora goat, merino sheep, pot-bellied pig |
| a butterfly or moth | hawk moth |
| a mollusk | giant clam |
| a crustacean | crab |
| a deciduous tree | sycamore |
| a conifer | sequoia, douglas fir, bald cypress |
| a water plant | bulrush |
| a drinking vessel | tankard |
| a car | vintage roadster |
| a sword | broadsword |
| a historical warrior | crusader |
| a robot | android |
| a knot | noose, hangman's knot |
| eyewear | round spectacles |
| an item on a ship | lifeboat |
| a winter sport | skiing |
| a two-wheeled vehicle | scooter |
| a telephone or radio | boombox |
| a cocktail | irish coffee |

**Member of a second category on the other side of the split**

| Category | Names |
|---|---|
| a deep-sea creature | vampire squid, giant isopod, dumbo octopus, frilled shark |
| a robot | robot vacuum, toy tin robot |
| a holiday decoration | sugar skull |
| a fairground attraction | cotton candy stand, pirate ship ride |
| an aircraft | fighter jet, stealth bomber |
| a car | jeep |
| an audio device | music box |
| a fishing or hunting item | hunting horn |
| a small carnivore | otter |
| a dress | flamenco dress |
| a historical weapon | javelin |
| a table | billiard table, card table |

**Ambiguous word, or shares its word with a name on the other side**

| Category | Names |
|---|---|
| a percussion instrument | triangle |
| a wind instrument | recorder |
| a drinking vessel | champagne flute |
| a mythical creature | basilisk serpent |
| a carnivorous or parasitic plant | ghost plant |
| an insect | ladybug, firefly |

**Categories removed**

| Category | Reason |
|---|---|
| a creature of a tide pool | its valid members are crustaceans, mollusks and fish of other lists |
| an autumn plant | a season and no kind; its shrubs, trees and flowers belong to other lists |
| a machine for energy | buildings, engines and devices without a common kind |

**Renamed:** `a loaf of bread` to `a kind of bread`; `a houseware for flowers` to `a flower pot or vase`; `a metal object finish` to `a metal surface`; `a clock` to `a clock or watch`.

**Added:** sea nettle, elkhorn coral, bubble coral, mushroom coral (a jellyfish or coral); slip knot, overhand knot (a knot); alpine skiing (a winter sport); motor scooter (a two-wheeled vehicle); ladybug, firefly (a beetle).

## What remains

- Names of unseen categories still share single words with training names, for example `spider crab` and `spider monkey`, or `ice hockey` and `ice storm`. No unseen name is also a training name.
- Overlap between training categories remains, for example musk ox and yak. It can lower hit rates on seen categories and cannot help unseen ones.
- Some names have a second meaning, such as python or tank. Each name is read after its category, which settles the meaning. The check with an unrelated context reads them without it.
- `contract.protected_names` finds no name of a validation or held-out hierarchy, and `contract.names_listed` finds no relative of a listed concept.
