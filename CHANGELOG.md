# Changelog

## Stage 1 — Semantic video retrieval

- Added 4 FPS timestamp-based sampling, a persistent CLIP index and global top-frame search.
- Added CLI tests, contact sheet generation and timing measurements.
- Recorded the five baseline results and the Q05 direction and event-order diagnostic.

## Stage 2 — Details and interactions
- Preserved the four-video frozen baseline and added a padded view and six overlapping crops.
- Added paired evidence, frame ranks, tests and a reproducible four-way scoring comparison.
- Selected 50/30/20 scoring as the multi-view default. The original blend remains available with --mode fusion.
