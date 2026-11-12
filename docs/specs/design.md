# Design

## Existing C++ path

The composition is OpenCV decode/sample/preprocess → C++ tensor packing/ranking → ONNX Runtime CPU classifier → one-clip CLI. The supported model contract is one float32 rank-5 input and rank-2 classifier logits; layouts NTCHW, NCTHW and NTHWC are explicit. Family transforms/configs are in src/video.cpp and configs/. Tests establish synthetic mechanics, not real-model processor parity or accuracy.

## Proposed frozen-probe evaluation

1. Pin checkpoint and processor revisions; record temporal sampling, pooling, class mapping and expected dimensions.
2. Build canonical HMDB-51 clip inventories for official splits 1–3; share eligible decoded clips among candidates.
3. Extract/cache frozen features with resumable metadata, train only the probe on official training clips, and evaluate on the paired official test clips.
4. Compare source-framework tensors and C++ preprocessing from identical frames. Set numeric tolerances before running; record max/mean absolute error, shape/layout and RGB order. Then compare decoder frame indices separately.
5. Export a matching pretrained classifier or trained probe with encoder + pooling + normalization + head as one ONNX logits graph where technically supported. Validate ONNX contract, label order and real CLI smoke.
6. Compare source-framework and ONNX Runtime logits on identical preprocessed tensors.
7. Report metrics and runtimes separately. No C++ accuracy claim passes until tensor and logit parity do.

Artifacts include checkpoint and immutable revision/checksums; source commit; processor library/settings; sampling/frame IDs; pooling/normalization/head; train split/seed/hyperparameters; ordered labels; ONNX I/O names/types/shapes/layout; dataset split and decode failures; parity tolerances/results; software/hardware and timing procedure.

The upstream HMDB benchmark README/configs specify concrete PE Video, V-JEPA 2 and VideoPrism checkpoints, input sizes/frame counts, pooling and a VideoPrism Transformers revision. V-JEPA 2 mean pooling is explicitly a protocol limitation relative to its attentive pooler. Treat its scores as source context, never this project's targets or measurements.

## Separate temporal action-recognition backend

Roboflow's action-recognition request carries model_id, a URL or base64 video, optional class_filter/confidence/include_candidates. Response includes timeline spans plus source_fps, frame_count, classified windows and span semantics. The current source defines request/response entities and maps spans back to source-frame coordinates. A proposed adapter should preserve this contract at a typed boundary and pass through backend errors/cancellation.

The two adapters must remain distinct:

- **V-JEPA 2.1:** Roboflow's package includes a trained frame-anchored multilabel span head. Its recorded input is RGB, BCTHW, direct square bilinear resize with antialiasing. It produces independent sigmoid class scores and class-specific span boundaries; same-class touching/overlapping spans merge into class_union, while cross-class overlaps remain. Confidence thresholds, configured window overlap and end-aligned final windows are also part of the contract. The temporal head cannot be represented as this app's single-label logits without a separately trained/exported classifier. This package differs from the HF checkpoint lead and current C++ family default.
- **Cosmos 3 Edge:** Roboflow's temporal adapter calls a generative reasoner and parses textual spans. Fine-tuned packages may declare sliding-window or whole-video sampling. Zero-shot mode requests whole-video sampling but caps the base-model call at 76 frames (about 19 seconds at the default 4 FPS); longer clips may still be divided. It emits unscored spans with unconstrained descriptions. These mode differences affect class filtering, confidence, latency, and stream suitability.

Roboflow source documents both self-hosted inference-models and HTTP/Workflows use; therefore neither should be labeled API-only. Hosted and self-hosted execution still need separate operational specs for credentials, model loading, GPU/memory, cancellation, timeouts and availability. The C++ ONNX app remains a third backend. A future unified CLI must not flatten span timelines into top-k logits.

## GPU validation runbook

Before a hosted run, inspect available Brev cloud and Connect instances, select hardware using measured peak memory, and estimate hourly cost. Prepare a pinned environment (model/package revision, dependencies, driver and runtime), run a short model-load/inference check, and record utilization/peak memory before a full benchmark. The [Colab-to-Brev GPU cheat sheet](https://olibartfast.ninja/blog/colab-to-brev-gpu-cheatsheet.html) is an operational reference. Brev inventory was checked 2026-11-12 and returned no cloud workspaces and no Connect nodes; no GPU runtime test was performed.

## Traceability

| Requirements | Design |
| --- | --- |
| R1, R3, R9, N1 | Frozen-probe manifest and split workflow |
| R2, N2 | Canonical split inventories and resumable extraction |
| R4–R7, N3 | Tensor/logit parity and ONNX classifier gates |
| R8 | Separate accuracy/timing report |
| R10, N4 | Typed temporal request/response and explicit coordinate semantics |
| R11, N5–N7 | Backend boundary and separate operational/security tasks |
