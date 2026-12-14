# Roadmap

Status describes delivered behavior, with validation evidence linked separately.

| Phase | Outcome | Status | Packet / evidence |
| --- | --- | --- | --- |
| 0 — Existing native runtime | One-clip CPU classification and synthetic mechanics. | Implemented baseline; tests were recorded previously and are not rerun for this documentation correction. | [Existing design/test history](../docs/design.md), [build](../CMakeLists.txt). |
| 1 — Public Cosmos GPU smoke | One real temporal inference with saved spans, revisions, logs and memory. | Brev smoke passed on one A6000 with the pinned zero-shot adapter; Colab notebook runtime and Drive output persistence remain untested. | [Requirements](2026-11-12-colab-gpu-smoke/requirements.md), [plan](2026-11-12-colab-gpu-smoke/plan.md), [evidence](2026-11-12-colab-gpu-smoke/validation.md). |
| 2 — Admit one real classifier | Complete model/head/label manifest and official HMDB-51 inventory. | Candidate artifact checks and pinned 51-class split inventory pass. VideoMAE source/ONNX, same-frame processor/C++ parity and one real-clip smoke pass; the manifest validator still reports unadmitted. HMDB clips were not decoded and no accuracy was measured. | [Model packet](2026-11-12-model-validation/requirements.md), tasks T1–T5, [candidate protocol](../docs/validation/videomae-first-candidate.md), [tool usage](../docs/validation/experiment-admission.md). |
| 3 — Prove classifier parity | Frozen head/export, tensor and logit agreement, then controlled three-split results. | VideoMAE tensor, source/ONNX, native, same-frame C++ preprocessing and one real-clip smoke gates pass. HMDB evaluation and three-split metrics remain pending. | [Model plan](2026-11-12-model-validation/plan.md), tasks T3–T6, T9, T11, [candidate protocol](../docs/validation/videomae-first-candidate.md). |
| 4 — Temporal API boundary | Typed timeline output and error handling without changing the clip classifier. | Planned. | [Model plan](2026-11-12-model-validation/plan.md), T7. |
| 5 — Trained temporal comparison | Compare V-JEPA 2.1 and Cosmos under their actual task contracts. | Planned; trained V-JEPA package unavailable. | [Model validation](2026-11-12-model-validation/validation.md), T8. |
| 6 — DINOv3 video candidate | Determine whether a frozen DINOv3 image backbone plus a trained attentive probe can be admitted as a CPU ONNX clip classifier. | Specified only; no weights, training, export, parity or accuracy checks executed. | [Requirements](2026-12-14-dinov3-video-classification/requirements.md), [plan](2026-12-14-dinov3-video-classification/plan.md), [validation](2026-12-14-dinov3-video-classification/validation.md). |

## Deferred

C++ GPU providers, streaming/sliding-window product UI, annotated-video output, install/package exports, dataset expansion beyond the initial protocol and production serving. Create a dated packet before implementing one of these increments.

## Replan record

2026-11-12: generic `docs/specs` documents were insufficient for the requested SDD skill. Adopted root constitution and dated requirements/plan/validation packets while retaining old links. GPU provisioning and insufficient-credit failures led to Colab; uploaded notebook is prepared, not executed. Existing smoke code predates these corrected packets, a process deviation recorded in validation.
