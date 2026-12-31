# Agent log

## Stage 1

- **Instruction.** I asked ChatGPT to implement a CLIP baseline with separate indexing and search commands, automated checks and GPU support. It generated the initial code and suggested a query variation experiment.
- **Verification.** I ran both unit tests locally (2/2 passed), indexed 480 frames, searched in a separate process and ran four Q05 variations against the same index. The before and after prompts both selected V2 at 56.0 s.
- **Decision.** I retained the baseline and documented its event-order limitation. A plausible timestamp alone does not demonstrate temporal reasoning.

## Stage 2
- Instruction: implement spatial views and compare the same evidence frames with the frozen run, keeping both CLI commands.
- Check: I inspected the original footage for Q08 and Q13 and ran four blends. The initial blend corrected Q08 but moved Q12 to the opening of the clip. The agent tested peripheral marker preservation, coverage and scoring.
- Decision: choose C to retain the gym match and recover the previous Q12 frame. Leave Q13 documented as a temporal failure. The agent assisted with code, analysis and documentation.

## Stage 3
- Instruction: preserve Stage 2 and implement an evidence-based rejection rule with a separate calibration split.
- Check: manual review identified four absent descriptions. The agent compared the calibration scores and tested the rejection schema, fallback candidate, candidate spacing, threshold isolation and false-negative accounting.
- Decision: compare raw similarity and z-scores with an image-text verifier. Evaluate rejection separately from timestamp correctness.
- Follow-up: the BLIP run rejected Q11 and no false matches. I asked the agent to use existing embeddings only. The agent added a phrase-consistency check, tests for mismatched scenes and competing colors, and a decision replay. The final report separates threshold fitting from the remaining examples and flags the exploratory design.
- Final review: Q08 moved from the correct gym table to a hallway despite an unchanged presence label. I separated the presence gate from ranking and added a regression test and an all-query timestamp check. The earlier contrast report is retained under stage3/contrast_first/.
