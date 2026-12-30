# Find the moment · AI2SEE Stage 1

Search a collection of silent MP4s by natural language. Each query returns the single highest-scoring frame across all clips. See [answers](answers.json), [measurements](results/metrics.json) and the [agent log](AGENT_LOG.md).

![Highest-ranked frame for each question, with clip ID, time in seconds and cosine similarity](results/contact_sheet.jpg)

## Reproduce

Use Python 3.11 in a fresh virtual environment. The first run needs internet access for the pretrained weights. Run from the repository root. Supply local MP4s in videos/ with unique filename stems as clip IDs. The input JSON is an array of objects with id and text fields. See [queries.json](queries.json).

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The reported run used Windows, Python 3.11.9 and PyTorch 2.12.1+cu126. To match that GPU setup, install the following before requirements.txt and append --batch 8 to the index command. The CLI defaults to 16 on CUDA and 4 on CPU. Reduce the batch size if memory is limited.

```sh
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
```

## Retrieval design

1. Decode each clip once with PyAV. Select the first available frame at or after each quarter-second target, skipping missed targets. Four samples per second balance encoding cost and coverage of brief actions. Events shorter than the interval may be missed. Timestamps use actual presentation times relative to the supplied video stream start.
2. Encode frames in batches using [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, with standard preprocessing. Store normalized vectors, IDs, timestamps, model metadata and JPEG previews locally.
3. A separate process encodes each query and computes exact dot products against all normalized frame vectors. At 480 frames this is a small matrix operation. The maximum cosine similarity (−1 to 1) is a ranking score, not a calibrated probability. Stage 1 always returns FOUND. The contact sheet uses cached previews without reopening the videos.

## Baseline on the supplied clips

| Query | Clip | Seconds | Cosine | Visual review |
|---|---|---:|---:|---|
| Q01 | V1 | 57.500 | 0.2899 | Waiting area with multiple benches |
| Q02 | V2 | 18.267 | 0.2977 | White bus in foreground |
| Q03 | V2 | 34.000 | 0.2875 | Cyclist visible between parked vehicles |
| Q04 | V1 | 57.500 | 0.2653 | Person appears seated on a red bench near windows |
| Q05 | V2 | 56.000 | 0.2384 | Pedestrian in foreground. Direction assessed using a second frame below |

These are qualitative observations. There are no ground-truth accuracy claims.

## Q05 failure analysis

**Hypothesis.** A visible pedestrian may drive the match even when the requested direction or event order changes. The baseline scores each frame independently.

**Test.** Keep the index fixed and vary the wording. Run the following after indexing.

```sh
python main.py search --index index --queries experiment_queries.json --out experiments/answers.json
```

| Variation | V2 time (s) | Cosine |
|---|---:|---:|
| E01 · Left after bus and bicycle are gone | 56.000 | 0.2384 |
| E02 · Pedestrian crossing, direction unspecified | 54.767 | 0.2529 |
| E03 · Walking right | 54.767 | 0.2609 |
| E04 · Before bus and bicycle appear | 56.000 | 0.2540 |

**Finding.** The pedestrian appears farther left at 56.000 s than at 54.767 s. That supports leftward motion, yet the rightward query retrieves the same moment as the direction-neutral query. The before and after prompts also select the same frame. The foreground bus and cyclist appear earlier at 18.267 s and 34.000 s. A distant bus-like vehicle remains visible near the right edge, so complete absence throughout the scene is uncertain.

**Decision.** Keep the baseline unchanged. Q05 is a plausible match, but the ranking does not verify event order. Several words changed between E01 and E04, so this is a diagnostic, not an isolated causal test. A follow-up would change only before/after or left/right and verify event times and pedestrian displacement across neighboring frames.

## Performance

| Measurement | Observed value |
|---|---:|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Encoded frames | 480 (240 per clip), 4 FPS, batch 8 |
| Model setup | 259.96 s |
| Indexing excluding setup | 41.96 s |
| Total build | 301.93 s |
| Index including previews | 19,809,881 bytes (18.89 MiB) |
| Vector file | 983,168 bytes |
| Warm latency, median / mean | 9.27 / 15.48 ms |

Warm timing includes tokenization, text encoding, transfer and ranking after one warm-up. It excludes model loading, disk reads of the index and sheet generation. Each of five queries was timed once. The 46.38 ms observation raises the mean, so these are preliminary measurements. Previews account for 94.9% of storage.

## Credits

The contact sheet contains sampled, resized and labeled frames from MEVA, Kitware Inc. and IARPA, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). AI2SEE supplied trimmed, muted and transcoded excerpts. See [CREDIT.txt](CREDIT.txt) for sources. Original videos and the private index are excluded.

Method reference: [Radford et al., Learning Transferable Visual Models From Natural Language Supervision (2021)](https://proceedings.mlr.press/v139/radford21a.html).
