# Requirements — DINOv3 video classification candidate

Created: 2026-12-14. Branch: `main` (specification only; no implementation branch yet). Roadmap: [phase 6](../roadmap.md).

Constitution: [mission](../mission.md), [technical stack](../tech-stack.md), [delivery sequence](../roadmap.md). Source evidence: [sources](sources.md). Related protocol: [real-model and temporal validation](../2026-11-12-model-validation/requirements.md).

## Goal and boundary

Determine whether a DINOv3 image backbone, kept frozen per frame and paired with a separately trained temporal classifier head, can be admitted as a clip classifier for this repository's C++ CPU ONNX CLI. The candidate must satisfy the existing single-input, single-logits contract and the same manifest, preprocessing-parity, logit-parity, evaluation and timing evidence requirements as the existing six families.

DINOv3 is not a video classification model out of the box. Its official release provides image backbones and selected image/task heads, not a released video attentive-probe checkpoint or training implementation. The paper evaluates video classification using a frozen backbone plus a trained 4-layer attentive probe over patch features from 16 frames. This packet specifies how to reproduce and test that pattern locally; it does not treat the paper's reported 7B results as this repository's results or as a reason to skip admission gates.

This is a specification only. No DINOv3 code, weights, training, export, parity run or benchmark has been implemented or executed by this packet.

## In scope

- Select and pin one practical DINOv3 variant and a video classifier head protocol, including the paper-style attentive probe and its preprocessing contract.
- Reuse or extend the experiment manifest and validator to admit DINOv3-specific provenance without breaking manifest v1.
- Cache bounded, resumable frozen features; train only the temporal head on training splits; export encoder plus head as one ONNX logits graph.
- Establish source-processor to C++ tensor parity, source-framework to ONNX Runtime logit parity, and one real-clip native CLI smoke.
- If those gates pass, evaluate on the existing HMDB-51 three-split protocol and report CPU timing/resource evidence separately from accuracy.
- Optionally add a named `dinov3` family/config and documentation only after the candidate passes admission gates; direct `--config` overrides may be used during evaluation.

## Out of scope

- Implementing the DINOv3 backbone in C++, adding a GPU backend to the C++ CLI, streaming/sliding-window predictions, temporal span output or multilabel heads.
- Shipping model weights, datasets, credentials or generated outputs in the repository.
- Claiming zero-shot video classification, an official video head, or reproducing the paper's UCF101/SSv2/K400 numbers as local measurements.
- A full 7B evaluation by default. It remains a source-context/reference-only or separately authorized GPU experiment unless measured evidence shows it is practical for the declared target environment.
- Changes to existing six-family defaults, preprocessing families, CLI output format or model contract.

## Decisions and assumptions

- **Head protocol:** Use the paper's frozen-backbone attentive probe as the primary candidate: 16 frames sampled first/last/uniformly, each frame encoded independently at 256×256, 16×16 patch tokens with CLS discarded, projected to 1024 dimensions, concatenated to 4096 tokens and passed through four self-attention blocks to class logits. A simpler pooled linear probe may be reported only as a separate declared baseline, not silently substituted. Exact probe details missing from the paper (heads, positional/temporal encoding, dropout, initialization) must be recorded before training.
- **Variant assumption:** Start with a distilled ViT variant (ViT-B/16 or ViT-L/16) to keep CPU inference and ONNX artifacts tractable. The published video table reports only ViT-7B/16; smaller variants require their own trained probe and evaluation. A selected-variant table is part of admission. Selecting 7B for the CPU CLI requires measured size, memory and latency evidence first.
- **Preprocessing assumption:** Use the paper's video inference recipe — RGB, ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, center square crop and resize to 256×256 — while explicitly comparing it with DINOv3's released image transform (`Resize((256, 256))` direct resize) and recording which one the source reference uses. Existing `PreprocessConfig` with `shortest_edge: 256` is the starting override; resize-order, interpolation and antialias differences must be measured, not assumed equal. Add a named `dinov3` family only if the candidate is admitted.
- **Evaluation assumption:** HMDB-51 official splits 1–3 remain the first controlled local evaluation, matching the existing model-validation protocol. UCF101/SSv2 comparisons from the paper are external context; SSv2 motion sensitivity is a known limitation of per-frame image features and must not be hidden.
- **Admission boundary:** Preserve the existing CPU CLI contract in [src/inference.cpp](../../src/inference.cpp) and [src/main.cpp](../../src/main.cpp). A candidate graph must resolve to one float32 rank-5 batch-one input and one float32 `[1, classes]` logits output; encoder tokens, embeddings or auxiliary inputs are not admissible outputs/interfaces.
- **Licensing:** DINOv3 weights are gated and governed by the DINOv3 License, separate from this repository's MIT license. The user/operator must accept the license terms; credentials and gated download material stay out of the repository and logs.

## Functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| D1 | Treat DINOv3 as a frozen image backbone plus a separately trained temporal classifier, and record the evaluation mode and provenance honestly. | Manifest/result states `supervised_probe` (or a verified pretrained classifier if one becomes available), encoder checkpoint/revision, head type/provenance and pretraining overlap as known or explicit unknown. No report calls DINOv3 an out-of-the-box video classifier or claims an official video head. |
| D2 | Pin all immutable source, model, processor and head artifacts and record checksums/ordered labels. | DINOv3 source commit, checkpoint name/revision/digest, Hugging Face revision where applicable, preprocessing reference, probe config/seeds and ordered classes are recorded. Missing or non-immutable fields block admission. Validator extension, if any, is versioned and preserves manifest v1 validation. |
| D3 | Select a concrete candidate variant and demonstrate its runtime feasibility instead of inheriting the 7B paper configuration. | Selection table records variant, parameter count, ONNX/external-data size, memory and CPU feasibility. 7B paper results are labeled external context; no 7B CPU claim without measured latency, memory and disk evidence. Smaller variants remain unmeasured for video until their own probe and evaluation pass. |
| D4 | Establish an explicit DINOv3 preprocessing contract and compare source-processor tensors with C++ preprocessing on identical decoded frames. | Config records frame count, RGB order, sampling, crop/resize order, interpolation, antialias, scale/offset, mean/std and layout. Same decoded frames yield exact frame indices and shape/layout match; tensor max/mean error meets thresholds fixed before the run. Paper recipe versus released image transform is documented; parity failure blocks C++ accuracy claims. |
| D5 | Keep the encoder frozen and train/evaluate the probe without test leakage. | Encoder parameters/hashes are unchanged before/after training; class order, seeds, train-only normalization (if any), head architecture, learning rate/weight-decay search and validation-based selection rule are persisted before test evaluation. Train/test splits match official HMDB-51 splits and are disjoint. |
| D6 | Export encoder, positional/temporal handling, pooling and classifier head as one valid ONNX logits graph satisfying the native contract. | Graph has one float32 rank-5 batch-one input (e.g. `[1,16,3,256,256]` `NTCHW`, or a tested dynamic temporal axis with `--frames`) and one float32 rank-2 `[1, classes]` output. Auxiliary masks/coordinates/embeddings are embedded or baked into the graph. Labels match class count/order; external-data files are declared and hashed; native graph-contract checks pass. |
| D7 | Prove source-framework to ONNX Runtime logit parity and native C++ tensor/real-clip smoke. | On identical preprocessed tensors, source and ONNX logits meet predeclared max/mean absolute-error tolerances with top-k agreement recorded. Native CLI output on the identical C++ tensor and a real-video smoke are finite and label-consistent. Any parity failure blocks admission and is recorded. |
| D8 | If parity passes, evaluate on the same official HMDB-51 splits 1–3 and compare only under the declared protocol. | Raw per-split/seed top-1/top-5, mean/std and failure/decode accounting are published. Eligible clip IDs/class order match the existing protocol across candidates. Paper UCF101/SSv2/K400 results are clearly separated from local HMDB-51 measurements and never presented as local results. |
| D9 | Measure accuracy separately from runtime and resource cost. | Report records environment, CPU/thread settings, input frames/resolution, model graph and external-data sizes, decode/preprocess timing separately from warmed CPU inference (median/p90, repeats, warm-up, model-load exclusion) and peak memory where measured. Any GPU measurement is labeled separately and does not imply C++ GPU support. |
| D10 | Keep the existing application contract and existing families stable; make any packaging additive and documented. | Existing CTest suite passes unchanged. A named `dinov3` family, if added, has explicit config/default tests, CLI usage/docs updates and source parity evidence. State clearly whether the candidate is admitted, rejected or deferred; update roadmap/changelog/validation links and keep weights/results out of git. |

## Non-functional requirements

- **N1 Reproducibility:** Every result ties to repository commit, DINOv3 source/model revision, processor/settings, manifest, split inventory, seeds, environment and raw artifact paths.
- **N2 Resource bounds:** Feature extraction is resumable and bounded-memory; model downloads and dataset access are explicit operator steps, not runtime application requirements. Large weights/caches stay out of version control and generated results stay in ignored locations.
- **N3 Honest admission:** Embeddings/patch tokens are not logits. Absence of an official video probe checkpoint, unpublished smaller-variant video accuracy and possible pretraining overlap remain explicit; no family-name inference substitutes for parity and evidence.
- **N4 License and secret handling:** DINOv3 license terms and gated access are recorded without committing tokens, private URLs or weights. Redistribution obligations and use restrictions are documented before distributing exported artifacts.
- **N5 Dataset governance:** Dataset terms, authenticity limits and decode failures are reported; no dataset clips are redistributed as part of this repository.
- **N6 Scope and coordination:** This packet authorizes specification only. Implementation, training, downloads and GPU execution require separate authorization; coordination follows the recommendation in [plan](plan.md#agent-workflow-recommendation).

## Dependencies and open questions

- Evidence: existing contract/heuristics live in [src/inference.cpp](../../src/inference.cpp), [src/main.cpp](../../src/main.cpp) and [src/video.cpp](../../src/video.cpp); manifest admission is in [experiment-admission](../../docs/validation/experiment-admission.md) and [validate_experiment.py](../../scripts/validate_experiment.py).
- Evidence: source references and evidence limits are pinned in [sources](sources.md).
- Open: which distilled variant is the first candidate (ViT-B/16 versus ViT-L/16 versus ConvNeXt or another released size) and whether a GPU reference run of ViT-7B/16 is authorized.
- Open: exact attentive-probe implementation details not fully specified in the paper, and whether to evaluate a pooled linear-probe baseline alongside it.
- Open: whether the first local dataset remains HMDB-51 or a UCF101/SSv2 subset is added for comparability; dataset access/rights are not yet established for this packet.
- Open: whether gated DINOv3 weight access/license acceptance is available to the operator; no download is assumed.
- Open: numeric tensor/logit parity thresholds, probe seed budget and head-selection rule must be fixed before running the relevant gates.

## Definition of done

D1–D10 have checks in [validation](validation.md) with recorded evidence. A candidate is admitted only after all blocking parity, contract, leakage and provenance gates pass; otherwise it remains blocked, rejected or deferred with the reason recorded. Passing the specification or synthetic mechanics alone is not admission.
