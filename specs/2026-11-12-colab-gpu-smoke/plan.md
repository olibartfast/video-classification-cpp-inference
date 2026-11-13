# Plan — Colab Cosmos GPU smoke

## Group 1 — Prepare the exact adapter smoke

Deliver the [standalone harness](../../scripts/cosmos3_action_smoke.py) pinned to Roboflow and HF revisions. Sample RGB frames at four FPS and retain hashes, raw generation, spans and environment. Validate input/sample bounds and reject an unexpected installed VCS commit.

Checkpoint: syntax and static source review pass; this checkpoint proves preparation only. Status: prepared before this corrected packet.

## Group 2 — Provide a persistent Colab workflow

Embed the harness in the [notebook](../../notebooks/cosmos3_roboflow_gpu_smoke.ipynb), mount Drive, inspect the assigned GPU, install pinned dependencies with the existing CUDA torch constraints, run a two-second smoke and save diagnostics/results/ZIP. Upload into the user's Colab Notebooks folder and verify metadata through the connector.

Checkpoint: notebook code compiles, embedded source matches, outputs are empty before execution, and Drive metadata confirms the artifact. Status: delivered; dependency installation has not run.

## Group 3 — Execute and inspect

1. Open the uploaded notebook, choose a GPU runtime, run all cells and authorize the Drive mount.
2. Inspect install and inference logs; if dependencies or memory fail, record the actual failure before changing the environment or clip size.
3. Inspect model/source revisions and hashes, raw answer and spans, coordinate bounds, dtype, timings and peak memory.
4. Record a passing, partial or failed runtime result in [validation](validation.md), linking the saved Drive run folder. Only a successful timeline closes phase 1.

Checkpoint: [runtime validation](validation.md) passes for the Brev smoke. Status: the real GPU inference is complete; executing the Colab notebook and verifying its Drive output persistence remain untested.

## Replan record

Brev provisioned an RTX 6000 Ada workspace that entered FAILURE before SSH. Reset returned Internal Server Error; the user authorized deletion. The L40S replacement was rejected for insufficient credits to fund thirty minutes. The user then selected Colab and explicitly requested the Google Drive connector. No GPU inference ran on Brev.

On 2026-11-13 the user resumed Brev and authorized one A6000 instance. After an initial partial run exposed a response-capture instrumentation error, the harness was corrected and the pinned zero-shot action adapter completed with one valid span. Evidence is retained locally under `results/cosmos3-smoke/`. The Drive notebook's execution and Drive persistence remain untested.

This corrected packet is a retrospective adoption of already prepared code. All new runtime steps must execute against the acceptance checks recorded here; do not backdate validation-before-implementation compliance.
