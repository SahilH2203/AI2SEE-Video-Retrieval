# Stage 3 · Final rejection rule

[Comparison by query](stage3/final/comparison.json) · [Counts by split](stage3/final/REPORT.md) · [Diagnostics](stage3/final/results/diagnostics.json)

## Why try a different rule?

The frozen system accepted all four absent requests. The BLIP threshold (−7.2171) rejected none of them and lost Q11, a genuine request. Its warm median was 173.62 ms versus 16.10 ms for Stage 2. In the original held-out split, plain CLIP rejected Q20 while losing Q04 and Q05. Z-score rejected no negatives and lost Q01 and Q15. BLIP lost Q11. These earlier results motivated a final exploratory experiment using only cached CLIP image embeddings.

## CLIP phrase consistency

Keep the Stage 2 score and up to three candidates spaced at least two seconds apart within each clip. A generic text heuristic extracts a leading phrase and optionally a worn, held or carried object. For each phrase, compare its best score anywhere in the archive to its score at the candidate. A large gap suggests that the object is better supported elsewhere. For a single recognized color, also compare alternative colors of the same phrase in the same frame. Ignore explicit and/or color lists.

Subtract the largest of the phrase gaps and twice the positive color gaps from each candidate's original CLIP score. The fixed factor two gives a short attribute change extra weight. It is a heuristic. Accept the query when any candidate meets the fitted cutoff. For accepted requests, retain the original top-ranked frame and its original ranking score. If none qualifies, emit only id and NOT_FOUND. Queries lacking an extracted phrase use unpenalized similarity.

Run `python finalize_stage3.py` from the repository root. The offline runner fits one cutoff using the same six calibration requests and balanced-accuracy rule below. It then runs the default search on all 20, checks each output against its decision and writes stage3/final/. The 14 remaining labels are excluded from fitting, but the heuristic was designed after seeing earlier errors on these requests. Treat this comparison as exploratory. No threshold is selected using the final 14 outcomes.

The method can miss an absent object when all frames support it equally poorly. Colors can refer to the background. A rare genuine object may be clearer in a different shot. A still frame cannot establish event order. Presence metrics and frame correctness are separate. See manual evidence below and inspect changed frames in the paired answers.

## Frozen baseline and manual evidence


The frozen Stage 2 commit cfe8a0df75b4de7f92648a7d2cd258f581546801 returned FOUND for all 20 queries on V1–V4. The four absent requests produced false matches. The baseline accepted 16/16 genuine requests, but that is an existence decision only. Q13 selects a person already standing. Q19 selects 51.767 s while manual review places the sunglass-wearing customer's exchange around 1–2 s. These are localization concerns.

## Validation protocol

The split was specified before fitting thresholds. Q02, Q06, Q08 and Q17 are present calibration requests. Q14 (cyclist in a gym) and Q16 (yellow school bus) are absent. Manual review found a cyclist outdoors and a white bus. A single lower bound on CLIP similarity cannot separate the calibration set. Q14 scores 0.2838 and Q16 scores 0.2812, both above Q06, Q08 and Q17.

The remaining 14 requests include 12 genuine requests and two negatives (Q18, Q20). They are held out from threshold fitting. Earlier development used some of these clips and questions. This is a small rejection evaluation on familiar footage, not an independent benchmark. One negative changes held-out specificity by 50 percentage points.

## Earlier BLIP experiment

1. Rank all sampled frames with the Stage 2 multi-view blend. Keep up to three top candidates, skipping frames within two seconds of an earlier selection from the same clip. This reduces near-duplicate checks.
2. Remove a leading search imperative and cross-check the description against each cached full-scene preview with [BLIP image-text matching](https://huggingface.co/Salesforce/blip-itm-base-coco), revision bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c. Use the match logit minus the non-match logit. No footage is sent to a service.
3. Return the first CLIP-ranked candidate meeting the verification threshold. Its score is the original ranking cosine blend. If all fail, return only id and NOT_FOUND. The model may overlook fine colors and actions, and a relevant frame outside the shortlist cannot be recovered.

The primary rule uses the maximum verifier margin for acceptance. Compare two alternatives: maximum blended CLIP similarity and its z-score across all frames. Each threshold maximizes balanced accuracy on six calibration examples subject to retaining at least three of four positives. Try midpoints between distinct observed scores plus an accept-all calibration option. Break ties by higher recall, then lower threshold. No negative rejection is guaranteed. The verifier controls the calibrated BLIP policy. Scores are not calibrated probabilities.

## Reproduce the earlier BLIP experiment

With Stage 2 dependencies, the existing eight-view index and the frozen baseline in stage3/baseline/answers.json, run:

```sh
python -m unittest -v
python run_stage3.py
```

The initial run downloads the verifier. The runner scores only the six calibration questions first. It writes rejection_config.json before scoring all 20. Keep this file with the code for inference. Only evaluation runners read labels_stage3.json. The calibrated BLIP policy loads the threshold from beside main.py, falling back to zero if missing. Pass --policy off for the frozen Stage 2 behavior. Calibration-only outputs use the uncalibrated zero threshold for diagnostics.

Compare [baseline](stage3/baseline/answers.json) and [updated results](stage3/improved/answers.json). [Evaluation](stage3/evaluation.json) contains separate calibration, held-out and aggregate presence decisions. TP means accepting a genuine request even if the timestamp is wrong. Review the [contact sheet](stage3/improved/results/contact_sheet.jpg) and neighboring original frames separately. Warm latency includes verification and preview reads, excluding model loads and sheet generation.

The [per-query audit](stage3/comparison.json) pairs baseline and updated records with presence labels. A changed timestamp is a review flag, not an automatic error. The held-out split is for reporting only. The four absent queries must not be hardcoded into search.

## Evidence review and final decision

The first contrast run rejected Q14, Q16 and Q20 and retained all 16 genuine requests. Q18 remained a false match: people were visible in the hallway without the requested helmet. The initial rule also substituted the first passing candidate for the original winner. This changed only Q08 among accepted answers, replacing the visible gym dispensers (V3 at 51 s) with a hallway table (V4 at 3.267 s). The contact sheet exposed a localization regression that presence metrics missed.

The final rule separates existence from ranking for every query. It uses the same maximum support, cutoff and acceptance decision, then returns the Stage 2 winner. A lower-ranked frame can supply support, so the returned frame does not necessarily pass on its own. A regression test checks this distinction. The runner verifies that no accepted clip or timestamp changes from the frozen baseline. This adjustment followed inspection of the calibration example Q08. The earlier held-out results also informed the experimental design. The 14-query split is exploratory.

Q13 and Q19 remain timestamp errors despite genuine requests. Q12 is close to the end of the interaction, so the exact reach is uncertain. The reported classification scores do not measure temporal localization.
