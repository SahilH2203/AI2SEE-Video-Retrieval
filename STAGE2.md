# Checkpoint 2 · What did peripheral views recover?

The frozen [Stage 1 commit](https://github.com/SahilH2203/AI2SEE-Video-Retrieval/tree/a569f60b73c3462555d7f56210877d58d3eae163) searched all four clips and all 13 questions before the implementation changed. [Baseline answers](stage2/baseline/answers.json) · [Baseline sheet](stage2/baseline/results/contact_sheet.jpg) · [Baseline metrics](stage2/baseline/results/metrics.json)

## Prediction and experiment

Q08 returned a hallway table at V4 11 s. Reviewing the footage showed silver dispensers on the lower-left table beside the gym bleachers in V3. On a 16:9 frame, a central square retains about 56% of the width. A peripheral table can disappear. I predicted that retaining the sides would promote a frame showing the gym dispensers above the hallway match. Similar-looking tables could also explain the confusion.

I held the model, 4 Hz sampling, batch size of eight and the candidate set of 960 frames fixed. The new index adds a padded full image and six overlapping square crops to the center view. Each regional square has a side about 72% of the shorter image dimension. Its location varies on a 3 by 2 grid in landscape orientation. The local score is the strongest regional similarity. A local match may omit context, so I tested the following blends on the same cached vectors.

| Center / full / local | Q08 | Q12 | Q13 |
|---|---|---|---|
| Frozen center only | V4 11.000 | V3 54.767 | V4 25.767 |
| Initial 35 / 25 / 40 | V3 51.000 | V3 0.267 | V4 1.267 |
| A 50 / 50 / 0 | V4 9.000 | V3 54.767 | V4 25.767 |
| B 60 / 40 / 0 | V4 11.000 | V3 54.767 | V4 25.767 |
| **C 50 / 30 / 20** | **V3 51.000** | **V3 54.767** | **V4 25.767** |

[All sweep results](stage2/sweep/summary.json) · [Initial ranks](stage2/improved/comparison.json) · [Final ranks](stage2/final/comparison.json)

## Decision and limitations

- Q08 at V3 51 s rose from center rank 175 to rank 1 under C. The dispensers are visible. Both zero-local blends missed, though full-frame scoring alone found V3. This supports testing peripheral coverage, without establishing one exclusive cause.
- Q12 regressed under the initial blend. At 0.267 s the person is away from the drinks. C restores the same frame as the baseline. At 54.767 s the person is by the table, near the transition to conversation. The exact reaching gesture remains uncertain.
- Q13 remains a miss. At 25.767 s the person is already standing. Manual review places rising around 14–15 s. Spatial views alone cannot verify the transition.
- Q01–Q05 retained their clip IDs. Q01–Q04 still show the requested evidence on visual review. Q05 moved from 56 to 57 s and still shows the pedestrian. Direction and ordering need neighboring frames. No clear earlier regression was visible. Q06–Q07 show persistent objects. Q09–Q11 retain plausible scenes and actions, though the thumbnails alone cannot establish every clothing detail.
- C was the only tested blend to retain the Q08 correction and restore the Q12 baseline frame together. The same 13 questions guided selection and review. No held-out accuracy is claimed.

## Resource cost

| Measurement | Frozen baseline | Initial eight views |
|---|---:|---:|
| Embeddings | 960 | 7,680 |
| Indexing excluding setup | 84.39 s | 259.01 s |
| Index including previews | 35.32 MiB | 48.45 MiB |
| Warm median | 6.65 ms | 9.10 ms |
| Warm mean | 8.68 ms | 10.19 ms |

[Initial timings](stage2/improved/results/metrics.json) · [Final C timings](stage2/final/results/metrics.json)

C reuses the identical eight-view index, so the 3.07× build cost and 37% storage increase remain. Search timing follows one warm-up and includes text encoding, transfer and exact ranking once per question. Sheet rendering and comparison are excluded. Short timing samples are noisy.

## Reproduction details
Run the README commands. The default selected mode is C. Use --mode fusion for the original 35/25/40 blend. The older Stage 1 commit with the same four files and combined questions reproduces the frozen baseline. To rerun the sweep and verify C using the cached multi-view index:

```sh
python fusion_sweep.py
python finalize_stage2.py
```

The paired sheet places baseline frames on the left and C on the right. Each comparison entry tracks both winning frames under every scoring mode. Ranks count strictly higher scores plus one. The center column is recomputed from the multi-view index. The saved frozen answers determine the left-hand frame identity.
