# AI2SEE · Repeated video search

[24 answers](answers.json) · [Stage 4 report](stage4/REPORT.md) · [Event sequences](stage4/cached/sequence.jpg) · [All frames selected](stage4/cached/contact_sheet.jpg) · [AI log](AGENT_LOG.md)

## Run
Use Python 3.11, a fresh virtual environment and local MP4 files named by clip ID. Install the appropriate PyTorch build and dependencies. The CLI uses the existing Stage 3 contrast_config.json. The first model load requires cached OpenAI CLIP ViT-B/16 weights or access to Hugging Face. No original footage is needed by the search command after indexing.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Use all_public.json for all 24 questions. The old queries.json contains Stage 1 inputs. Run with --batch 8 for the recorded indexing setup. The default CLI handles arbitrary query IDs and texts. Index sampling uses clip-relative presentation times at 4 Hz. Search uses the earlier 50/30/20 center, full and local score with a phrase-consistency gate, followed by same-clip temporal localization. The score field is the original full-query blend at the returned timestamp. Time constraints and transition scores influence selection. See [Stage 2](STAGE2.md) and [Stage 3](STAGE3.md).

## Reproduce the experiment
Keep the submitted Stage 3 answers for all 24 questions under stage4/baseline/answers.json. To recreate them with this code, pass --policy contrast to search and use all_public.json. Build the eight-view index under index/stage2_multi, or reuse the matching local Stage 2 index. Run `python finish_stage4.py` from this directory with cached CLIP weights. It works offline and writes answers.json and stage4/ outputs. The script keeps an existing root answers.json in stage4/previous_root.json on its first run. Historical answers remain in Git.

The two benchmark arms both perform temporal retrieval. [Uncached measurements](stage4/uncached/metrics.json) and [cached measurements](stage4/cached/metrics.json) include the per-query samples. [Comparison](stage4/comparison.json) shows the separate frozen Stage 3 run and Stage 4 decisions. The generated strip marks the returned sample in the middle. References are estimates, not labels. Inspect nearby frames before relying on motion or interaction claims.

The contact sheets contain resized and labeled excerpts of MEVA imagery from Kitware Inc. and IARPA, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [V1–V2](CREDIT.txt) and [V3–V4](CREDIT_stage2.txt) for original sources and edits by AI2SEE. Model: [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16). [Paper](https://proceedings.mlr.press/v139/radford21a.html).
