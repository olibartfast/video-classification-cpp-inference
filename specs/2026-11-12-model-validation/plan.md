# Plan — real-model and temporal validation

Follow the [roadmap](../roadmap.md) and the checkpoints below. The original T1–T11 identifiers are preserved. Runtime completion requires evidence in [validation](validation.md); source inspection alone is not sufficient.

## Thin phases and integration checkpoints

1. **Artifact and split admission:** T1–T2 produce one complete candidate manifest and a common official-split inventory. Checkpoint: reject missing heads, labels or processor provenance before extraction.
2. **One real classifier:** T3–T5 train/export one matching head and prove tensor/logit parity. Checkpoint: run the existing synthetic suite and one real-clip smoke without changing the CLI output contract.
3. **Controlled comparison:** T6 and T11 extend only admitted candidates across three splits; T9 separately admits the HF V-JEPA 2.1 checkpoint. Checkpoint: publish raw results and parity evidence before ranking models.
4. **Temporal contract:** T7 introduces an optional HTTP boundary with typed spans and error handling. Checkpoint: contract fixtures must cover source-frame mapping and preserve the existing clip CLI behavior.
5. **Self-hosted comparison:** T8 tests the distinct temporal adapters when their packages are available. T10 is narrowed to the active [Colab smoke packet](../2026-11-12-colab-gpu-smoke/plan.md), which provides the first real runtime evidence before broader comparison.

## Task groups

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
| T10 | Validate public Cosmos GPU inference in the separate Colab packet. | R1, R8, N7 | Preparation exists; GPU execution remains pending. Follow the Colab packet for pinned dependencies/model, source hashes, real spans, timing and peak memory. Record provider failures and never treat static notebook checks as runtime validation. |
| T11 | Evaluate VideoMAE, ViViT and TimeSformer candidates against pinned checkpoints. | R1–R8, N1, N3 | For each candidate, establish an actual pretrained classifier or trained probe, exact processor parity, logits graph and official-split results; leave any unresolved model unsupported. |


## Replanning and integration

The initial generic documents were committed as `00f0014`. This correction adopts the requested SDD layout, preserves existing requirement/task identifiers, and separates prepared artifacts from unexecuted validation. The isolated documentation branch is `docs/adopt-sdd-workflow`; integrate its constitution, packets, compatibility links and changelog together. No architecture or runtime behavior changes are included in this correction.
