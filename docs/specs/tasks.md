# Tasks and acceptance

All tasks are proposals; this document does not claim execution. Keep dependencies in order and leave a candidate blocked when evidence or artifacts are unavailable.

| ID | Task | Requirements | Exit criteria |
| --- | --- | --- | --- |
| T1 | Define a versioned experiment manifest and validator. | R1, R6–R9, N1, N3 | Candidate admission rejects missing revisions, head status, preprocessing, labels or graph contract; unknown provenance remains explicit. |
| T2 | Audit HMDB-51 official splits and common decoded sample IDs. | R2, N1, N2 | Splits 1–3 are represented, train/test IDs are disjoint, shared eligible clips and failures are recorded. Dataset sourcing/license is documented before any download. |
| T3 | Run frozen probes for reference-supported PE Video, V-JEPA 2 and VideoPrism candidates. | R1–R3, R8 | Pinned configs; cached train/test features; frozen encoder; fixed seeded head protocol; per-split outputs. Unsupported checkpoint/API stays blocked. |
| T4 | Establish C++ preprocessing parity for one classifier candidate. | R4, R7 | Same decoded frames yield documented shape/layout/color and pass predeclared max/mean error tolerance; actual video frame selection is separately compared. |
| T5 | Export a matching pretrained classifier or trained probe as a single logits ONNX graph and compare logits. | R1, R5–R7, N3 | Float32 rank-5 batch-one input and rank-2 logits output, explicit layout, finite predictions and exact labels; predeclared source-vs-ONNX logit error/top-k check passes; synthetic CLI check and real-model smoke pass. |
| T6 | Publish HMDB benchmark and CPU timing results. | R2–R9, N1 | Three split metrics and seeds with mean/std, separate preprocess and warmed CPU inference timing, environment, raw artifacts, and both parity gate statuses. |
| T7 | Prototype a Roboflow temporal API adapter as an optional backend. | R10–R11, N4–N5 | Contract tests cover request/response schema, URL and base64 input handling, inclusive frame indices/FPS conversion, candidates, filtering, cancellation, timeout and errors. Keys are secret-managed. Does not alter existing logits output. |
| T8 | Compare Roboflow self-hosted action adapters. | R10–R11, N2, N5 | V-JEPA 2.1 and Cosmos 3 Edge are tested as separate adapters; record package/config revisions, backend/device, resource bounds and semantic differences. Confirm exact weight/license and hardware requirements before deployment. |
| T9 | Evaluate the HF V-JEPA 2.1 checkpoint as an independent clip classifier candidate. | R1, R4–R7, N3 | Verify revision, processor, actual pretrained or trained classifier head, explicit 384 preprocessing, tensor/logit parity and one-logits ONNX artifact. Otherwise remain blocked. |
| T10 | Validate GPU execution for a selected model with pinned Brev environment. | R1, R8, N7 | Inspect Brev cloud and Connect inventory, estimate cost and select hardware from measured memory; pin dependencies/driver/runtime/model; complete dry-run and full-run measurements. Current inventory lists no workspaces or Connect nodes; no GPU runtime has been validated. |
| T11 | Evaluate VideoMAE, ViViT and TimeSformer candidates against pinned checkpoints. | R1–R8, N1, N3 | For each candidate, establish an actual pretrained classifier or trained probe, exact processor parity, logits graph and official-split results; leave any unresolved model unsupported. |

## Verification map

- Existing local tests: classification, video preprocessing and synthetic ONNX CLI integration. They cover mechanics only.
- Proposed classifier evidence: manifest validation, official split audit, cache completeness, label-order validation, processor tensor parity, framework-vs-ONNX logits parity, ONNX contract and real-clip smoke.
- Proposed temporal adapter evidence: typed schema/coordinate tests and backend-specific end-to-end tests; maintain semantics for V-JEPA class_union versus Cosmos instances/unscored output.
- Proposed GPU evidence: inventory status, pinned runtime manifest, cost estimate, peak-memory and utilization records. At spec time Brev inventory listed no cloud workspaces or Connect nodes.
- Report evidence: every score/timing links to pinned model/data/config and raw measurement artifacts. Do not promote an untested checkpoint lead to a supported model.
