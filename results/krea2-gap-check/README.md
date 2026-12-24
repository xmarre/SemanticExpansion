# Records of the generic-prompt gap check

## Marked regions

`regions.jsonl` has one line for each of the 24 generic images (seeds 16 to 39). The regions were marked by eye before any model value for a spatial comparison existed.

- `monstera`: boxes `[x0, y0, x1, y1]` as fractions of width and height, around leaves read as Monstera. The list is empty where the blind plant label has no Monstera.
- `monstera_uncertain`: cut or lobed leaves that can also belong to another plant, or that are too dark or too small to decide. They are not in `monstera`.
- `banana_like`: boxes around the leaves and the stems of the tall banana-like clumps. Boxes of one image can overlap, and they contain background between the leaves.
- `scene`: `wall`, `forest` or `sky`. `style`: `photo` or `painted`. `red_foliage`: conspicuous red or pink leaves or bracts.
- `note`: exceptions for that image.

Box edges were read from a grid and have an error of about 0.01 to 0.02. `monstera` and `banana_like` boxes overlap in some images. A comparison of the two regions must decide how to treat the shared area.
