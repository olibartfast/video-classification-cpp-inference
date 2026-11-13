# Validation — real-model and temporal validation

This packet tracks classifier and temporal validation. The VideoMAE candidate has passed deterministic tensor, same-frame preprocessing and one real-clip smoke; no dataset accuracy evaluation has been executed. Preserve R1–R11 and N1–N7 from [requirements](requirements.md). The [GPU packet](../2026-11-12-colab-gpu-smoke/validation.md) owns the standalone temporal smoke evidence.

## Requirement-to-check map

| Check | Requirements | Procedure and passing observation | Current evidence |
| --- | --- | --- | --- |
| V1 — Artifact admission | R1, R6, R7, N1, N3 | Run the manifest validator on complete and deliberately incomplete manifests. Only complete pinned artifacts with a known head, labels, shape and processor may proceed to independent admission gates. | 23 validator tests pass. The cached VideoMAE candidate manifest, graph contract, checkpoint/ONNX/label hashes validate. Manifest admission remains false; see [candidate protocol](../../docs/validation/videomae-first-candidate.md), [tool usage and schema](../../docs/validation/experiment-admission.md), and [synthetic fixtures](../../tests/test_experiment_validation.py). |
| V2 — Split integrity | R2, N2 | Audit all three official train/test lists, class order, decode failures and common eligible clip IDs. Assert train/test disjointness and identical per-split clip universe across folds. | Pinned Serrelab HMDB-51 split archive inventory passes: 51 classes, 6,766 listed clips, 6,371 assigned train/test IDs, 3,570/1,530 train/test rows per split, identical clip universes and no overlap. Archive SHA-256: `229c94f845720d01eb3946d39f39292ea962d50a18136484aa47c1eba251d2b7`. `unar` extracted the files to `results/hmdb51/testTrainMulti_7030_splits-1/`; the adjacent directory without `-1` came from an unsuccessful 7z attempt and was not audited. This is inventory-only: no videos were decoded and authenticity/decode flags remain false. Local JSON evidence is `results/hmdb51/split-audit.json` (ignored). |
| V4–V5 — Processor and logits parity | R4–R7 | Compare the source processor and C++ preprocessing on identical decoded frames, then compare source and ONNX logits on identical tensors. | Passed for the real clip detailed in the evidence log: same-frame tensor max/mean error `4.7684e-7`/`7.2584e-8`; exact selected-frame identity; source/ONNX max/mean logit error `1.6213e-5`/`2.2608e-6`; exact top-5. Native video probabilities agree with ONNX on the identical C++ tensor within `8.3616e-7`. |
| V3 — Frozen training | R3, N1 | Check encoder parameters remain unchanged; persist seeds, training-only normalization and head-selection protocol before test evaluation. Re-run a declared seed and compare recorded outputs. | Pending feature extraction/training. |
| V4 — Processor parity | R4, R7 | Feed identical decoded frames to the source processor and C++ packing. Compare RGB, layout, crop/resize, frame indices and max/mean absolute tensor error against thresholds fixed before the run. Compare decoding policy separately. | Passed on `/home/oli/repos/llama.cpp/tools/mtmd/test-3.mp4`, SHA-256 `95a9776a0e7f8d6ab1ba67a31dbb09a4c04ffda3c853fd933624e3496fa970a5`. For 240 decoded frames, selected `[0,16,32,48,64,80,96,112,127,143,159,175,191,207,223,239]`; independent sequential decode matched selected pixels exactly. Tensor max/mean errors were `4.7684e-7`/`7.2584e-8`, under frozen `0.05`/`0.005`. |
| V5 — Logit parity | R5, R6 | Validate exported graph and labels, feed identical tensors to framework and ONNX Runtime, then compare finite logits, max/mean error and top-k under predeclared tolerances. Run native real-clip smoke. | Source/ONNX on the VideoMAE-processed clip tensor passed with max/mean error `1.6213e-5`/`2.2608e-6` and exact top-5 `[292,24,100,11,38]`. The native video CLI returned the same top-5 with finite probabilities and matching labels; against ONNX on its identical C++ tensor, the probability max error was `8.3616e-7` (limit `1e-6`). |
| V6 — Results and timing | R8, R9 | Inspect raw per-split/seed top-1/top-5, mean/std, known pretraining overlap and evaluation mode. Measure decode/preprocess separately from warmed CPU inference; include median/p90 and thread/environment settings. | Pending V2–V5. |
| V7 — Temporal contract | R10, N4, N5 | Add fixtures for URL/base64 input, candidates/filtering, inclusive source coordinates/FPS conversion, same-class and cross-class overlaps, unscored spans, window tails, timeout/cancellation and malformed input. Keys must be absent from artifacts/logs. | Pending backend implementation. |
| V8 — Backend separation | R11, N3, N5 | Verify explicit CPU ONNX, hosted HTTP and self-hosted runtime selection. Reject embeddings/timelines at the logits boundary. Real temporal packages run only in their matching backend. | Current source boundary inspected; new backend checks pending. |
| V9 — Reproducible GPU evidence | N7, R1, R8 | Execute the [GPU packet checks](../2026-11-12-colab-gpu-smoke/validation.md); require actual spans, pinned environment, timings and memory before claiming runtime support. | Public Cosmos temporal smoke passed on Brev; evidence is in the GPU packet. This does not validate a classifier, C++ GPU backend, or HMDB result. Colab runtime persistence remains untested. |
| V10 — Scope and integration | N6 | Check roadmap statuses against delivered files and evidence; keep future work identified as planned. Preserve current C++ interfaces and existing synthetic regression checks for any later implementation change. | Documentation consistency checked separately below. |

## Native regression procedure for later code changes

```bash
cmake --preset release
cmake --build --preset release --parallel 2
ctest --preset release
```

Expected: successful configure/build and classification, video and cli_smoke passing. The current release suite passed using the cached ONNX Runtime 1.21 SDK; evidence is recorded below.

## Documentation adoption checks

Before integration, check root constitution and both dated packets exist, local Markdown targets resolve, original R1–R11/T1–T11 are preserved, and statuses agree across specs and runbook. Run `git diff --check`; compile the standalone Python script and all notebook code cells without importing GPU dependencies. Check the notebook embeds exactly the committed harness and contains no saved outputs.

## Evidence log — 2026-11-12

| Check | Result | Evidence |
| --- | --- | --- |
| Pinned source inspection | Observed; not a runtime pass. | [Source revisions and adapter files](sources.md). |
| V1–V8 classifier checks (as of 2026-11-12) | Not executed. | The VideoMAE candidate, export, and tensor-fixture checks were run on 2026-11-13 as recorded below. V9's separate Cosmos temporal smoke is recorded above. |
| Documentation adoption | Passed, 2026-11-12. | Root constitution and both dated packets exist; all local links in 18 Markdown files resolve; R1–R11/T1–T11 preserved. Script and five notebook code cells compile; embedded harness matches; outputs empty; `git diff --check` passes. |

## Evidence log — 2026-11-13

| Check | Result | Evidence |
| --- | --- | --- |
| T1/V1 VideoMAE candidate tensor smoke | Passed for the frozen tensor fixture; manifest remains unadmitted. | See [candidate protocol and limits](../../docs/validation/videomae-first-candidate.md). Ignored local artifacts under `results/videomae-kinetics400/` record the checkpoint/config/processor hashes, strict 198-tensor load including the legacy bias conversion, exact 36-projection equivalence, fixed tensor hash, source/ONNX logits, native CLI output, and verified manifest. |
| T2/V2 HMDB split inventory | Passed as inventory-only. | Pinned Serrelab archive SHA-256 `229c94f845720d01eb3946d39f39292ea962d50a18136484aa47c1eba251d2b7`; 51 classes, 6,766 listed clip IDs, 6,371 assigned train/test IDs; each split has 3,570 train and 1,530 test rows; no overlap/errors. Decoding and authenticity verification were not performed. Ignored JSON: `results/hmdb51/split-audit.json`. |
| Native regression after exporter availability | Passed. | Release configure/build and all 3 CTest cases passed using the cached ONNX Runtime 1.21 SDK. The classifier consumed the same little-endian tensor fixture and matched the source top-5; this did not run the video preprocessing path. |
| T4/V4 no-antialias baseline | Failed as expected and retained. | First comparison without antialias had max/mean tensor error `0.52521`/`0.008741`, exceeding frozen thresholds. The corrected explicit checkpoint config enables the source processor's antialiased bilinear resize. Baseline tensors remain under ignored `results/videomae-video-smoke/test-3/`; independent reviewer recomputed the failure. |
| T4–T5 real-clip and parity gates | Passed, 2026-11-13. | `results/videomae-video-smoke/test-3-aa-final/run.json` contains frame/image/tensor/logit hashes, CLI logs and parity metrics. The source processor's torchvision backend produces the same-frame comparison; source tensors and native inputs have separately recorded hashes. This is one real-clip smoke, not HMDB accuracy or a performance result. |
| Transformers consumed-source provenance | Partially verified. | Installed Transformers 5.14.1 model, VideoMAE processor and shared image backend source hashes match the raw files at declared upstream commit `a08ace4bbd97e721c98751deec37d87b026acadc`. The uv-installed wheel has no direct URL metadata, so full distribution revision remains unverified. See ignored `results/videomae-kinetics400/transformers-source-provenance.json`. |

## Deviations and open gates

The corrected specification adopts an existing repository. The original generic specs and smoke harness were committed before the required SDD packet existed. This cannot be relabeled as validation-before-code. VideoMAE source/ONNX and same-frame processor thresholds are recorded and passed. The first implementation without antialias failed and remains documented. Full Transformers distribution provenance and HMDB evaluation remain open.

The old requirement/task IDs remain unchanged. Additional GPU-specific requirements use G1–G6 to avoid pretending the prepared smoke fulfills every full-experiment requirement.
