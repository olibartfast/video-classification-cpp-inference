# Validation — real-model and temporal validation

Defined for future implementation; no real-model evaluation has been executed here. Preserve R1–R11 and N1–N7 from [requirements](requirements.md). The [GPU packet](../2026-11-12-colab-gpu-smoke/validation.md) owns the standalone smoke evidence.

## Requirement-to-check map

| Check | Requirements | Procedure and passing observation | Current evidence |
| --- | --- | --- | --- |
| V1 — Artifact admission | R1, R6, R7, N1, N3 | Run the future manifest validator on complete and deliberately incomplete manifests. Only complete pinned artifacts with a known head, labels, shape and processor are admitted. | Pending implementation; no validator command exists yet. |
| V2 — Split integrity | R2, N2 | Audit all three official train/test lists, class order, decode failures and common eligible clip IDs. Assert train/test disjointness and identical per-split evaluation sets across candidates. | Pending dataset acquisition/audit. |
| V3 — Frozen training | R3, N1 | Check encoder parameters remain unchanged; persist seeds, training-only normalization and head-selection protocol before test evaluation. Re-run a declared seed and compare recorded outputs. | Pending feature extraction/training. |
| V4 — Processor parity | R4, R7 | Feed identical decoded frames to the source processor and C++ packing. Compare RGB, layout, crop/resize, frame indices and max/mean absolute tensor error against thresholds fixed before the run. Compare decoding policy separately. | Pending first exact checkpoint and thresholds. |
| V5 — Logit parity | R5, R6 | Validate exported graph and labels, feed identical tensors to framework and ONNX Runtime, then compare finite logits, max/mean error and top-k under predeclared tolerances. Run native real-clip smoke. | Pending real export; synthetic coverage is insufficient. |
| V6 — Results and timing | R8, R9 | Inspect raw per-split/seed top-1/top-5, mean/std, known pretraining overlap and evaluation mode. Measure decode/preprocess separately from warmed CPU inference; include median/p90 and thread/environment settings. | Pending V2–V5. |
| V7 — Temporal contract | R10, N4, N5 | Add fixtures for URL/base64 input, candidates/filtering, inclusive source coordinates/FPS conversion, same-class and cross-class overlaps, unscored spans, window tails, timeout/cancellation and malformed input. Keys must be absent from artifacts/logs. | Pending backend implementation. |
| V8 — Backend separation | R11, N3, N5 | Verify explicit CPU ONNX, hosted HTTP and self-hosted runtime selection. Reject embeddings/timelines at the logits boundary. Real temporal packages run only in their matching backend. | Current source boundary inspected; new backend checks pending. |
| V9 — Reproducible GPU evidence | N7, R1, R8 | Execute the [GPU packet checks](../2026-11-12-colab-gpu-smoke/validation.md); require actual spans, pinned environment, timings and memory before claiming runtime support. | Notebook uploaded; runtime pending. |
| V10 — Scope and integration | N6 | Check roadmap statuses against delivered files and evidence; keep future work identified as planned. Preserve current C++ interfaces and existing synthetic regression checks for any later implementation change. | Documentation consistency checked separately below. |

## Native regression procedure for later code changes

```bash
cmake --preset release
cmake --build --preset release --parallel 2
ctest --preset release
```

Expected: successful configure/build and classification, video and cli_smoke passing. This documentation correction does not rerun the native suite or claim a new model passed it.

## Documentation adoption checks

Before integration, check root constitution and both dated packets exist, local Markdown targets resolve, original R1–R11/T1–T11 are preserved, and statuses agree across specs and runbook. Run `git diff --check`; compile the standalone Python script and all notebook code cells without importing GPU dependencies. Check the notebook embeds exactly the committed harness and contains no saved outputs.

## Evidence log — 2026-11-12

| Check | Result | Evidence |
| --- | --- | --- |
| Pinned source inspection | Observed; not a runtime pass. | [Source revisions and adapter files](sources.md). |
| V1–V9 real-model checks | Not executed. | No trained head, exported real-model logits, dataset metrics or GPU output has been produced. |
| Documentation adoption | Passed, 2026-11-12. | Root constitution and both dated packets exist; all local links in 18 Markdown files resolve; R1–R11/T1–T11 preserved. Script and five notebook code cells compile; embedded harness matches; outputs empty; `git diff --check` passes. |

## Deviations and open gates

The corrected specification adopts an existing repository. The original generic specs and smoke harness were committed before the required SDD packet existed. This cannot be relabeled as validation-before-code. All new implementation/runtime work must use these criteria before execution. Numeric parity thresholds remain intentionally undecided until an exact candidate is selected, and must be set before measuring it.

The old requirement/task IDs remain unchanged. Additional GPU-specific requirements use G1–G6 to avoid pretending the prepared smoke fulfills every full-experiment requirement.
