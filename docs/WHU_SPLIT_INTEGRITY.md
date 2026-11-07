# WHU-CD split integrity (2026-11-07)

No split exists to audit under `orbit_v1` (assignment unknown), so this covers what *can* be checked: the 7,620-patch pool and the legacy name evidence.

| Check | Result |
|---|---|
| Patches in pool / unique ids / unique positions | 7620 / 7620 / 7620 |
| Grid | 127 x 60, every position a multiple of 256, no overlap (stride = size) |
| Duplicate T1 images (pixel hash) | 0 |
| Duplicate T2 images | 0 |
| Duplicate T1+T2 pairs | 0 |
| Repeated label hashes | 5696, all of them the 5695 empty masks (+1 shared hash); legitimate recurrence, **nothing removed** |
| Empty-label patches | 5695 of 7620 (74.7 %) |
| Patches touching padding | 186; 60 straddle the train/test seam of the concatenated image |
| Legacy names | 6096 train / 762 val / 762 test, A = B = label names, indices contiguous per split, no coordinates |
| Original pixels / masks | unreadable (mode 770, group postgraduate); not inspected |

## Leakage
* Source-level leakage cannot be assessed: with an unknown assignment there are no splits to compare. If the original split is a patch-level random division of the grid (what the counts suggest),
  adjacent patches of one scene can land in different splits; that would be a property of the original protocol and must be reported, not corrected, once the assignment is recovered.
* The pool itself contains no duplicated imagery. Identical masks were not treated as duplicates.
* The official 1260/690-tile archive split (512x512, train/test regions) is spatially separated, but is a different protocol; it is not mixed with `orbit_v1`.
