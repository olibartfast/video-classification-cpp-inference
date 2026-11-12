# Requirements

## Goal and boundary

Specify a reproducible HMDB-51 frozen-encoder evaluation for candidates that can be exported as classifiers for this repository's C++ CLI. In parallel, capture requirements for a possible Roboflow-compatible temporal action-recognition adapter. Keep the current CPU ONNX clip-classification path stable until a separately accepted implementation changes it.

The reference project contributes an evaluation precedent: frozen V-JEPA 2, VideoPrism and PE Video features with trained probes on HMDB-51. This repository has six tested preprocessing families (VideoMAE, ViViT, TimeSformer, PE Video, V-JEPA 2 and VideoPrism), but synthetic CLI tests and family support do not establish a real checkpoint, head, parity, or accuracy.

## Functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| R1 | Record each candidate's immutable checkpoint/package revision, source code revision, processor, temporal policy, pooling/head, ordered classes, and artifact checksums. | Complete manifest exists for every scored candidate. Missing facts block admission and stay explicitly unknown. |
| R2 | Evaluate HMDB-51 official splits 1, 2 and 3 on identical decodable clip IDs and class order for all candidates within each split. | Split inventory documents official train/test membership; train/test disjoint; decode failures reported and common eligible IDs recorded. |
| R3 | Keep the encoder frozen; fit normalization and heads on training data only. Set seeds, head type, hyperparameters and selection rule before test evaluation. | Reproducible per-split run configs and results; no test data used for model/head selection. |
| R4 | Compare source processor tensors with C++ preprocessing from the same decoded frames before comparing accuracy. | Shape/layout and channel order checked; max/mean absolute error and frame indices recorded against numeric tolerances declared before the run. Failed parity blocks a C++ accuracy claim. |
| R5 | Compare source-framework and ONNX Runtime logits on identical preprocessed tensors, as well as checking graph structure. | Logit max/mean absolute error and top-k agreement pass predeclared tolerances; mismatches block parity and accuracy claims. |
| R6 | C++ classifier artifacts use one float32 rank-5 batch-one input and one float32 rank-2 [1, classes] logits output. Auxiliary processing, pooling and classifier head must be embedded in the graph. | ONNX contract check passes; finite logits and label count match; synthetic CLI test and real-model smoke both pass. |
| R7 | Keep tensor layout explicit (NTCHW, NCTHW or NTHWC); resolve dimensions from model graph or explicit frame override. | Artifact manifest records full graph shape and chosen layout; invalid mismatch fails early. |
| R8 | Report accuracy separately from runtime. Accuracy includes per-split top-1/top-5 and mean/std over declared seeds. Runtime separates decode/preprocess from warmed CPU inference; identify model load and warm-up treatment. | Report includes environment, CPU/thread settings, input frames/resolution, repetitions, median/p90 and links to raw outputs. |
| R9 | Label zero-shot/pretrained-classifier and supervised-probe results distinctly; record known pretraining provenance and possible data overlap limitations. | Every result states evaluation mode and provenance, including unknown values. |
| R10 | Any temporal API adapter preserves class labels, frame coordinates, FPS, confidence and span semantics, and exposes window/stride behavior. | Contract tests cover timestamps, overlapping classes, confidence filtering, window boundary behavior, malformed inputs and cancellation/errors. |
| R11 | Keep C++ clip classification, hosted HTTP inference, and self-hosted Roboflow inference as explicit backends. Do not infer backend/model compatibility from a shared model name. | User-facing backend selection and docs identify which artifact/runtime is being invoked; no hosted credentials are implied by a local model ID. |

## Candidate and integration matrix

| Candidate | Evidence/status | Disposition |
| --- | --- | --- |
| VideoMAE, ViViT, TimeSformer | Local family preprocessing and synthetic ONNX CLI coverage; no real model parity/benchmark claimed. | Candidate after a matching pretrained classifier or trained probe, immutable artifact/label provenance, and R1–R7 gates. |
| PE Video | Local preprocessing family. Upstream HMDB config identifies facebook/pe-av-large-16-frame (16 frames at 336 pixels; video tower only); reference probe uses CLS features. | Probe candidate; produce a single logits graph before C++ admission. |
| V-JEPA 2, VideoPrism | Upstream HMDB configs identify facebook/vjepa2-vitl-fpc64-256 (64 frames at 256; mean pooling in reference, with attentive-pooler caveat) and google/videoprism-base-f16r288 (16 frames at 288, revision refs/pr/4; mean pooling). Local preprocess families exist. | Probe candidates; pin exact artifacts, train heads, test parity and export. |
| HF V-JEPA 2.1 checkpoint apiantonio/vjepa2.1-vit-base-384 | A lead in docs/datasets.md. This is distinct from Roboflow's trained temporal package; its 384 input/preprocessing contract differs from this repo's V-JEPA 2 defaults. | Conditional clip-classifier experiment only after verifying task head and exact processor; use explicit config, parity and logits export. |
| Roboflow V-JEPA 2.1 action model type vjepa2-1-vitb-384 | Roboflow inference docs describe a versioned package with encoder plus learned frame-span head; trained project ID and key are needed. Input uses direct square RGB bilinear resize with antialiasing, BCTHW layout; the head emits independent sigmoid class scores and class-specific span boundaries. Same-class touching spans merge; cross-class overlaps remain. | Candidate for a Roboflow temporal adapter, not synonymous with the HF checkpoint or this repo's V-JEPA 2 family. For clip CLI, a separate verified logits export is required. |
| Roboflow/NVIDIA Cosmos 3 Edge action recognition | Roboflow inference source wraps a Cosmos reasoner with fine-tuned span prompting and parsing. Fine-tuned packages may record sliding-window or whole-video sampling. Zero-shot uses whole-video mode but the base adapter caps an untrained call at 76 frames; at the documented default 4 FPS that is about 19 seconds, so longer clips can still split into spans. Fine-tuned and zero-shot modes differ in vocabulary and windowing. | Candidate for a separate temporal backend. It is not an ONNX logits model; choose and specify a Roboflow API adapter or self-hosted inference-models runtime. |

## Non-functional requirements

- **N1 Reproducibility:** Every result is tied to source revisions, manifest, data split, seeds and environment.
- **N2 Resource bounds:** Feature extraction is resumable and bounded-memory. No runtime dataset/model download is required.
- **N3 Honest admission:** Embeddings or spans are not logits. A verified pretrained classifier may be used; otherwise train a probe. No head or class order is inferred from an encoder name.
- **N4 Temporal correctness:** Frame indices are zero-based and inclusive when an upstream contract says so; convert to seconds using the returned/source FPS and document rounding.
- **N5 Security:** API keys come from runtime secrets/environment and never enter manifests, logs or checked-in examples.
- **N6 Scope:** Dataset/model acquisition, training, hosted calls, GPU provisioning and deployment are deferred implementation and validation work.
- **N7 GPU reproducibility:** A GPU experiment records machine/driver/runtime/model revisions, measured peak memory and cost estimate. Brev inventory was checked 2026-11-12: no cloud workspaces or Connect nodes were listed; no GPU run has been performed.
