# Repeated video search | Checkpoint 4

## Evidence and ordering
The Stage 3 gate and eight-view CLIP ranking choose the clip. For before/after clauses, split target and reference, smooth reference similarities within that clip and mask targets on the wrong side. For departure, use the end of the dominant episode. For rising, compare standing vs seated evidence on both sides of each candidate (1.5 s). Return the target time and its original full-query similarity.

| Query | Frozen Stage 3 | Final | Estimated reference(s), seconds |
|---|---|---|---|
| Q05 | V2 57.000s | V2 57.000s | 21.000, 35.500 |
| Q13 | V4 25.767s | V4 1.267s | rise |
| Q21 | V2 57.000s | V2 57.000s | static |
| Q22 | V2 18.267s | V2 18.267s | 34.000 |
| Q23 | V4 27.267s | V4 53.767s | 26.267 |
| Q24 | V3 53.000s | V3 53.000s | 50.267 |

Changed clip, time or status vs Stage 3: Q13, Q23.
Reference times are model estimates. Sequence evidence cannot verify identity, exact hand contact or travel direction. A misidentified reference can mask the correct target.

## Matched repeated-search experiment
NVIDIA GeForce RTX 3050 Laptop GPU, CLIP ViT-B/16, 960 frames at 4 Hz, 7680 views encoded. Both arms reuse the same index. Recorded original build: 259.01 s including image extraction, 291.58 s with setup. Payload: 50,802,733 bytes. Folder including logs: 50,803,360 bytes.

| Text embedding cache | Cold (s) | Warm median (ms) | Warm p95 (ms) |
|---|---:|---:|---:|
| Off | 10.212 | 31.453 | 46.061 |
| On | 7.495 | 1.942 | 4.048 |

Median ratio (off/on): 16.20x. All 24 clip, status and timestamp outputs matched across cache settings (score tolerance 1e-5). This checks equivalence, not retrieval accuracy.
Each arm starts in a fresh Python process. Cold measures script entry through the first answer including imports, model and index loading. OS disk cache may persist. Clear text cache, warm up on 24 queries, then time 3 passes individually (72 samples per arm). Synchronize CUDA at timing boundaries. Include text extraction on misses, ranking, temporal logic and verification. Exclude report and image export. A 256-batch LRU reuses only text vectors, never answers. Unseen prompts still require encoding.

## Two observed failures
- Q13: The frozen baseline returned V4 at 25.767 s, when the
person was already standing. Temporal reranking selected
1.267 s, where the person remained seated. Manual inspection
places the actual transition around 14–15 s. Changes in nearby
people may have influenced the frame-level posture scores.
Person-specific tracking could help isolate the intended
transition.
- Q19: V4 51.767 s in the frozen run shows a similar table scene. The observed exchange was around 1–2 s. No explicit order clause triggers here, so the static interaction remains a limitation.

## AI decision
I kept the agent's caching idea with an equivalence check. I changed the proposed transition weighting after a synthetic postural test selected the first standing sample instead of the midpoint. The corrected test selects the midpoint. No timestamp labels feed retrieval.
