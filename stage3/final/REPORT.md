# Stage 3 results

Fitted support cutoff: 0.22596500. All 20 decisions replayed successfully.

Presence decisions only. Held-out rows were excluded from threshold fitting. The new heuristic was designed after earlier results were seen, so its comparison is exploratory.

| Split | Method | TP | TN | FP | FN | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|
| calibration | baseline | 4 | 0 | 2 | 0 | 50.0% |
| calibration | blip | 4 | 0 | 2 | 0 | 50.0% |
| calibration | contrast | 4 | 2 | 0 | 0 | 100.0% |
| calibration | clip | 4 | 0 | 2 | 0 | 50.0% |
| calibration | z | 4 | 0 | 2 | 0 | 50.0% |
| held_out | baseline | 12 | 0 | 2 | 0 | 50.0% |
| held_out | blip | 11 | 0 | 2 | 1 | 45.8% |
| held_out | contrast | 12 | 1 | 1 | 0 | 75.0% |
| held_out | clip | 10 | 1 | 1 | 2 | 66.7% |
| held_out | z | 10 | 0 | 2 | 2 | 41.7% |
| all | baseline | 16 | 0 | 4 | 0 | 50.0% |
| all | blip | 15 | 0 | 4 | 1 | 46.9% |
| all | contrast | 16 | 3 | 1 | 0 | 87.5% |
| all | clip | 14 | 1 | 3 | 2 | 56.2% |
| all | z | 14 | 0 | 4 | 2 | 43.8% |

- False matches rejected: Q14, Q16, Q20.
- Genuine requests lost: none.
- False matches still accepted: Q18.
- Accepted frames changed from baseline: none.
- Median warm latency in milliseconds: baseline 16.10, BLIP 173.62, final 27.53.

See [paired answers](comparison.json), [final sheet](results/contact_sheet.jpg) and [baseline sheet](../baseline/results/contact_sheet.jpg). A FOUND decision can still have the wrong timestamp. See [manual evidence notes](../../STAGE3.md).
