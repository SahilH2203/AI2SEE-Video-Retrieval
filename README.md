# AI2SEE · Search a video archive

## Checkpoint 3 · Rejecting unsupported requests

[Final report](stage3/final/REPORT.md) · [20 answers](stage3/final/answers.json) · [Contact sheet](stage3/final/results/contact_sheet.jpg) · [Calibration and limitations](STAGE3.md) · [Agent log](AGENT_LOG.md)

Use Python 3.11 and install requirements.txt. Supply local MP4s with unique clip IDs as filenames. The default uses the shipped contrast_config.json and the same eight-view CLIP index as Stage 2. It needs no labels, BLIP weights or baseline results at inference. On a new machine, cache the pinned CLIP model first or allow the first model load to fetch it. The offline experiment runner requires that model already cached.

```sh
python main.py index --videos videos --out index --batch 8
python main.py search --index index --queries queries_all_20.json --out stage3/replay/answers.json
```

The evaluator can use any paths, including the original interface:

```sh
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The repository root retains Stage 1 examples. Stage 3 outputs are under stage3/. To repeat the experiment with the archived comparisons and local index/stage2_multi run `python finalize_stage3.py`. For previous methods use `--policy off` (Stage 2) or `--policy calibrated` (BLIP).

## Previous checkpoint
**Checkpoint 2** · [Final answers](stage2/final/answers.json) · [Before and after](stage2/final/before_after.jpg) · [Rank comparison](stage2/final/comparison.json) · [Experiment report](STAGE2.md) · [Agent log](AGENT_LOG.md)

Stage 2 uses configuration C. It combines CLIP cosine similarities for the original center crop (50%), the padded full frame (30%) and the best of six regions (20%). A higher score ranks a frame higher. This score is not a probability. The maximum across all sampled frames produces one FOUND item per question.

## Run from the repository root

Use Python 3.11 and a fresh virtual environment. The first run downloads [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) at revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`. A CUDA installation is optional. The measured Windows run used Python 3.11.9, torch 2.12.1+cu126 and a laptop RTX 3050. For the same GPU build, install torch==2.12.1 and torchvision==0.27.1 from https://download.pytorch.org/whl/cu126 before the requirements.

Place the four local MP4s in videos/ with unique clip IDs as filenames. Use queries_all.json for all 13 questions. The original queries.json, answers.json and results/ at the repository root remain Stage 1 artifacts.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python main.py index --videos videos --out index/stage2_multi --batch 8
python main.py search --index index/stage2_multi --queries queries_all.json --out stage2/final/answers.json --baseline stage2/baseline/answers.json --policy off
```

The original interface accepts independent paths and arbitrary questions. For example, on a fresh checkout use the following commands with the evaluator's inputs. Omit --baseline for a new set of questions. Only the optional comparison uses saved answers.

```sh
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json --policy off
```

The index stores normalized vectors, model metadata, clip-relative presentation timestamps and private JPEG previews. Sampling takes the first decoded frame at or beyond each 250 ms target, skipping missed intervals. This limits cost while short actions can still fall between samples. Search reads the index independently of the MP4s.

Original footage and indexes stay local. The comparison and contact sheets contain resized, labeled frames from MEVA (Kitware Inc. and IARPA), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [V1–V2 credits](CREDIT.txt) and [V3–V4 credits](CREDIT_stage2.txt) for sources and AI2SEE edits. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html).
