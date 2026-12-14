# Validation — DINOv3 video classification candidate

This packet defines checks before implementation. No DINOv3 candidate has been trained, exported or run. Preserve D1–D10 and N1–N6 from [requirements](requirements.md). Paper figures are external source context, not local evidence.

## Requirement-to-check map

| Check | Requirements | Procedure and passing observation | Current evidence |
| --- | --- | --- | --- |
| DV1 — Honest model role and provenance | D1, N3 | Inspect manifest/results: evaluation mode, encoder revision/checkpoint, head provenance/training status, pretraining dataset/overlap (known or explicit unknown). Reject claims of an official video head or out-of-the-box video classifier unless evidence appears. | Pending. Public source inspection only: DINOv3 release documents a 4-layer attentive probe for video in the model card/paper but no released video probe checkpoint or training code found in the official repository. |
| DV2 — Artifact/manifest admission | D2, N1, N4 | Run the manifest validator on complete and deliberately incomplete DINOv3/probe manifests with and without `--verify-files`; check hashes, ordered labels, immutable revisions, license record and unknown-field rejection. Re-run existing manifest-v1 tests for compatibility. | Pending. Validator extension/reuse has not been implemented for DINOv3 probe artifacts. |
| DV3 — Variant feasibility boundary | D3, D9, N3 | Record selected variant, parameter count, ONNX/external-data size, target hardware and measured or estimated resource bounds. Confirm paper 7B numbers are labeled external and no 7B CPU claim exists without measured disk, memory and latency evidence. | Pending. Only paper ViT-7B/16 video results are currently documented; smaller variants have no local video evidence. |
| DV4 — Preprocessing parity | D4, D7, N1 | Feed identical decoded frames to the pinned source processor and C++ preprocessing; compare frame indices, RGB order, shape/layout and tensor max/mean absolute error against tolerances fixed before the run. Explicitly compare paper crop-then-resize with official direct resize and record interpolation/antialias behavior. | Pending. Protocol assumption uses 16 frames, 256×256, ImageNet normalization; no tensor comparison executed. |
| DV5 — Frozen training and leakage discipline | D5, D8, N1, N5 | Verify encoder weights/hashes unchanged before/after training; inspect class order, split disjointness, train-only normalization, seeds, probe hyperparameters and validation-based selection rule recorded before test evaluation; repeat a declared seed and check reproducibility. | Pending. No probe code, feature cache or training run exists. |
| DV6 — ONNX contract and export | D6, D2, N2, N4 | Inspect graph input/output names/types/shapes; confirm one float32 rank-5 batch-one input and one float32 `[1, classes]` output, embedded auxiliary processing, label count/order and hashed external-data files. Run existing `Classifier` checks and synthetic/CLI contract paths. | Pending. No DINOv3 ONNX graph exists. |
| DV7 — Logit parity and real-clip smoke | D7, D4, D6 | On identical preprocessed tensors, compare source-framework and ONNX Runtime logits (max/mean absolute error, finite values, top-k) against predeclared thresholds; compare native CLI output on the identical tensor and run one real-video smoke. Any failure blocks admission. | Pending. No parity metrics or smoke run exists. |
| DV8 — Controlled accuracy evaluation | D8, D5, D1, N1, N3 | After DV4–DV7 pass, evaluate official HMDB-51 splits 1–3 using the existing split inventory and identical eligible clip IDs/class order; record per-split/seed top-1/top-5 mean/std and decode failures. Separate paper UCF101/SSv2/K400 results from local HMDB-51 results. | Pending. No dataset clips were decoded or evaluated for DINOv3. |
| DV9 — Runtime and resource measurement | D9, D3, N1, N2 | Record environment/CPU/thread settings, input shape, external-data/model disk size and peak memory; measure decode/preprocess separately from warmed CPU inference (warm-up, repeats, median/p90, model load excluded). Label any GPU run separately. | Pending. No latency, memory or disk measurements exist. |
| DV10 — Compatibility and integration | D10, N6, N4 | Run the existing build/test suite; confirm no six-family defaults or CLI contract changed. If a named `dinov3` family is added, verify config/default tests, CLI docs and source parity evidence; validate links, roadmap/changelog status and that weights/results are not tracked. | Pending implementation. Specification-only check recorded below. |

## Native regression procedure for later code changes

```bash
cmake --preset release
cmake --build --preset release --parallel 2
ctest --preset release
```

Expected: successful configure/build and classification, video and `cli_smoke` passing. This procedure must be run for any later code change; it was not run for this documentation-only specification.

## Evidence log — 2026-12-14

| Check | Result | Evidence |
| --- | --- | --- |
| Specification and source review | Completed as documentation only, not runtime validation. | Created requirements/plan/validation/sources for the DINOv3 candidate. Inspected existing CLI contract, preprocessing code and experiment-admission tooling; pinned external source references in [sources](sources.md). |
| DV1–DV10 | Not executed / pending. | No implementation, model download, feature extraction, training, export, parity run, dataset decode or benchmark has been performed for this packet. Public DINOv3 paper/model-card/repository inspection is recorded as source context in [sources](sources.md), not as local results. |
| Documentation validation | Passed for the specification commit. | Checked local Markdown links and `git diff --check`; no code or runtime behavior changed. |

## Deviations and open gates

This packet is prospective: the specification predates implementation, downloads and validation. Open gates are gated weight/license access, variant selection, attentive-probe implementation details, preprocessing tolerance choice, dataset access and future parity/accuracy/runtime evidence. Until those close, the DINOv3 candidate remains **specified only** and must not be listed as a supported family.
