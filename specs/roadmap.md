# Roadmap

Status describes delivered behavior, with validation evidence linked separately.

| Phase | Outcome | Status | Packet / evidence |
| --- | --- | --- | --- |
| 0 — Existing native runtime | One-clip CPU classification and synthetic mechanics. | Implemented baseline; tests were recorded previously and are not rerun for this documentation correction. | [Existing design/test history](../docs/design.md), [build](../CMakeLists.txt). |
| 1 — Public Cosmos GPU smoke | One real temporal inference with saved spans, revisions, logs and memory. | In progress: harness and Drive notebook delivered; execution pending. Brev failed, user switched to Colab. | [Requirements](2026-11-12-colab-gpu-smoke/requirements.md), [plan](2026-11-12-colab-gpu-smoke/plan.md), [evidence](2026-11-12-colab-gpu-smoke/validation.md). |
| 2 — Admit one real classifier | Complete model/head/label manifest and official HMDB-51 inventory. | Planned. | [Model packet](2026-11-12-model-validation/requirements.md), tasks T1–T2. |
| 3 — Prove classifier parity | Frozen head/export, tensor and logit agreement, then controlled three-split results. | Planned; thresholds and first artifact unresolved. | [Model plan](2026-11-12-model-validation/plan.md), tasks T3–T6, T9, T11. |
| 4 — Temporal API boundary | Typed timeline output and error handling without changing the clip classifier. | Planned. | [Model plan](2026-11-12-model-validation/plan.md), T7. |
| 5 — Trained temporal comparison | Compare V-JEPA 2.1 and Cosmos under their actual task contracts. | Planned; trained V-JEPA package unavailable. | [Model validation](2026-11-12-model-validation/validation.md), T8. |

## Deferred

C++ GPU providers, streaming/sliding-window product UI, annotated-video output, install/package exports, dataset expansion beyond the initial protocol and production serving. Create a dated packet before implementing one of these increments.

## Replan record

2026-11-12: generic `docs/specs` documents were insufficient for the requested SDD skill. Adopted root constitution and dated requirements/plan/validation packets while retaining old links. GPU provisioning and insufficient-credit failures led to Colab; uploaded notebook is prepared, not executed. Existing smoke code predates these corrected packets, a process deviation recorded in validation.
