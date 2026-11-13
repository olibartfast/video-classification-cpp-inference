# Plan — real-model and temporal validation

Follow the [roadmap](../roadmap.md) and the checkpoints below. The original T1–T11 identifiers are preserved. Runtime completion requires evidence in [validation](validation.md); source inspection alone is not sufficient.

## Thin phases and integration checkpoints

1. **Artifact and split admission:** T1–T2 produce one complete candidate manifest and a common official-split inventory. Checkpoint: reject missing heads, labels or processor provenance before extraction.
2. **One real classifier:** T3–T5 train/export one matching head and prove tensor/logit parity. Checkpoint: run the existing synthetic suite and one real-clip smoke without changing the CLI output contract.
3. **Controlled comparison:** T6 and T11 extend only admitted candidates across three splits; T9 separately admits the HF V-JEPA 2.1 checkpoint. Checkpoint: publish raw results and parity evidence before ranking models.
4. **Temporal contract:** T7 introduces an optional HTTP boundary with typed spans and error handling. Checkpoint: contract fixtures must cover source-frame mapping and preserve the existing clip CLI behavior.
5. **Self-hosted comparison:** T8 tests the distinct temporal adapters when their packages are available. T10 is narrowed to the active [GPU smoke packet](../2026-11-12-colab-gpu-smoke/plan.md), which now records a successful pinned Cosmos runtime smoke before broader comparison.

## Task groups

| ID | Task | Requirements | Exit criteria |
| --- | --- | --- | --- |
| T1 | Define a versioned experiment manifest and validator. | R1, R6–R9, N1, N3 | Versioned metadata/checksum validator implemented and tested. VideoMAE manifest, graph, labels and artifact hashes validate; independent parity/smoke gates pass, while validator admission remains false by design. |
| T2 | Audit HMDB-51 official splits and common decoded sample IDs. | R2, N1, N2 | Pinned split archive inventory passes for 51 classes and all three folds. No video clips were supplied or decoded; common eligible decoded IDs remain pending. |
| T3 | Run frozen probes for reference-supported PE Video, V-JEPA 2 and VideoPrism candidates. | R1–R3, R8 | Pinned configs; cached train/test features; frozen encoder; fixed seeded head protocol; per-split outputs. Unsupported checkpoint/API stays blocked. |
| T4 | Establish C++ preprocessing parity for one classifier candidate. | R4, R7 | Passed for one local 240-frame clip. Same decoded frames produced exact RGB/layout/frame identity and passed frozen max/mean tensor tolerances. |
| T5 | Export a matching pretrained classifier or trained probe as a single logits ONNX graph and compare logits. | R1, R5–R7, N3 | VideoMAE graph contract, source/ONNX parity, native exact-tensor smoke and real-clip native smoke passed. This is one smoke clip, not a benchmark or dataset result. |
| T6 | Publish HMDB benchmark and CPU timing results. | R2–R9, N1 | Three split metrics and seeds with mean/std, separate preprocess and warmed CPU inference timing, environment, raw artifacts, and both parity gate statuses. |
| T7 | Prototype a Roboflow temporal API adapter as an optional backend. | R10–R11, N4–N5 | Contract tests cover request/response schema, URL and base64 input handling, inclusive frame indices/FPS conversion, candidates, filtering, cancellation, timeout and errors. Keys are secret-managed. Does not alter existing logits output. |
| T8 | Compare Roboflow self-hosted action adapters. | R10–R11, N2, N5 | V-JEPA 2.1 and Cosmos 3 Edge are tested as separate adapters; record package/config revisions, backend/device, resource bounds and semantic differences. Confirm exact weight/license and hardware requirements before deployment. |
| T9 | Evaluate the HF V-JEPA 2.1 checkpoint as an independent clip classifier candidate. | R1, R4–R7, N3 | Verify revision, processor, actual pretrained or trained classifier head, explicit 384 preprocessing, tensor/logit parity and one-logits ONNX artifact. Otherwise remain blocked. |
| T10 | Validate public Cosmos GPU inference in the separate GPU smoke packet. | R1, R8, N7 | Passed on Brev with pinned dependencies/model, hashes, a valid temporal span, timing and peak memory. Colab notebook execution and Drive persistence remain untested. |
| T11 | Evaluate VideoMAE, ViViT and TimeSformer candidates against pinned checkpoints. | R1–R8, N1, N3 | For each candidate, establish an actual pretrained classifier or trained probe, exact processor parity, logits graph and official-split results; leave any unresolved model unsupported. |


## Replanning and integration

The initial generic documents were committed as `00f0014`. This correction adopts the requested SDD layout, preserves existing requirement/task identifiers, and separates prepared artifacts from unexecuted validation. The isolated documentation branch is `docs/adopt-sdd-workflow`; integrate its constitution, packets, compatibility links and changelog together. No architecture or runtime behavior changes are included in this correction.
