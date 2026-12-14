# Plan — DINOv3 video classification candidate

Follow the [roadmap](../roadmap.md) and the requirements in [requirements](requirements.md). Runtime completion requires evidence in [validation](validation.md); source inspection, paper results and synthetic fixtures alone are not admission.

This plan is a proposal. No implementation, downloads, training or execution is authorized by writing it.

## Thin phases and integration checkpoints

1. **Protocol and artifact admission (DT1–DT2):** Choose candidate variant(s), confirm license/gated access, pin DINOv3 source/checkpoint/processor and define the attentive-probe protocol. Checkpoint: complete manifest/provenance validates, no official video head is assumed, and a feasible variant is selected over the 7B source context.
2. **Frozen features and probe training (DT3–DT4):** Establish the exact preprocessing config and source-processor tensor reference; cache frozen features for official HMDB-51 splits; train only the temporal head on training data. Checkpoint: encoder unchanged, splits/class order/seeds/selection rule recorded, training reproducible without test leakage.
3. **Export and parity gates (DT5–DT6):** Export encoder + probe as one ONNX logits graph; verify graph contract, source/ONNX logit parity, C++ preprocessing parity and a real-clip native smoke. Checkpoint: all blocking parity checks pass; otherwise stop before accuracy claims.
4. **Controlled evaluation and runtime report (DT7):** Evaluate official HMDB-51 splits 1–3, publish raw outputs and separated accuracy/timing/resource report, then decide admit/reject/defer. Checkpoint: evidence complete, comparison protocol matches existing candidates, status synchronized in roadmap/changelog.
5. **Optional packaging (DT8):** Only if admitted, add a named `dinov3` family/config and CLI/docs/tests; otherwise keep the candidate as explicit `--config` evaluation evidence or leave unsupported. Checkpoint: existing suite and new tests pass with no contract change.

## Task groups

| ID | Task | Requirements | Exit criteria |
| --- | --- | --- | --- |
| DT1 | Select candidate variant(s), confirm DINOv3 license/gated access and freeze the attentive-probe protocol details. | D1, D3, N1, N4 | Selection record lists variant, params, expected size, feasibility rationale and license status; probe architecture (frame count, patch projection, token count, four attention layers, positional/temporal encoding, dropout/initialization) is documented before training. 7B remains external context unless separately authorized. |
| DT2 | Extend or wrap the experiment manifest/validator for DINOv3 provenance and probe artifacts. | D1, D2, N1, N3 | Complete manifest validates; incomplete/unknown-field/immutable-revision cases fail closed; existing manifest v1 tests still pass; hashes and ordered labels are checked with `--verify-files`. |
| DT3 | Add the DINOv3 preprocessing configuration/reference and compare source processor with C++ preprocessing on identical frames. | D4, N1, N2 | Explicit config or named family candidate recorded; preprocessing recipe (paper crop+resize versus released direct resize) documented; same-frame tensor max/mean error and frame identity meet predeclared thresholds; resize-order/antialias differences recorded. |
| DT4 | Implement resumable frozen-feature extraction and train the probe on training splits only. | D5, D8, N1, N2, N5 | Cached features tie to clip IDs and checkpoint revision; encoder hashes unchanged; seeds, class order, normalization and validation-based selection rule persisted; no test frame or label influences training/selection; rerun produces reproducible metrics within declared tolerance. |
| DT5 | Export encoder + probe as a single ONNX logits graph and pass the native graph contract. | D6, N2, N4 | One float32 rank-5 input, one float32 `[1, classes]` output; auxiliary inputs embedded; fixed or tested dynamic temporal shape; external-data files hashed/declared; labels/count match; existing `Classifier` checks pass. |
| DT6 | Prove source/ONNX logit parity and C++ tensor/real-clip parity. | D4, D6, D7 | Source versus ONNX logits meet predeclared max/mean/top-k criteria on identical tensors; C++ CLI on identical tensor matches ONNX; one real-clip smoke returns finite label-consistent output; any failure is recorded and blocks admission. |
| DT7 | Run official HMDB-51 splits 1–3 evaluation and CPU timing/resource benchmark. | D8, D9, D10, N1, N3 | Per-split/seed top-1/top-5 mean/std, decode failures, raw artifacts and environment are recorded; decode/preprocess separated from warmed CPU inference with median/p90 and resource usage; paper results are clearly labeled external; final disposition recorded. |
| DT8 | Optionally package a named `dinov3` family and docs after admission. | D10, N1, N6 | Only on passing DT5–DT7: config/default/tests/docs added additively; full CTest suite passes; roadmap/changelog updated. If rejected/deferred, document that no runtime family was added. |
| DT9 | Conditional: evaluate ViT-7B/16 or another reference variant only if separately authorized with adequate GPU/offline capacity. | D3, D9, N2, N4, N6 | Scope, hardware, license, graph/external-data handling and evidence are recorded separately; never used to imply CPU CLI feasibility or substitute for the admitted variant's local evaluation. |

## Agent workflow recommendation

Following [choose-agent-workflow](https://github.com/olibartfast/skills/tree/master/choose-agent-workflow), the coordination choice for implementing this packet is provisional and advisory.

### Recommended setup

Start with **one agent with tools and selective context**, supported by a **generator/verifier check** at each checkpoint. Once the protocol, manifest, preprocessing config and probe interface are frozen, independent candidate variants or datasets may use **flat fan-out with one integration owner**. Do not start with hierarchical delegation.

### Why it fits

Phases DT1–DT6 are tightly coupled and discovery-heavy: manifest fields depend on processor behavior, export shape depends on probe design, and parity failures feed back into preprocessing/export decisions. Early parallel workers would duplicate context and risk inconsistent protocols. The quality bottleneck is admission correctness (no leakage, exact preprocessing, logits parity, honest provenance), which suits objective re-runs and a bounded verifier loop more than additional concurrent writers.

### Responsibilities and checks

- **Lead agent/owner:** owns the manifest, preprocessing config, probe/training code, export and evaluation artifacts; passes requirements and exact source references unchanged; keeps raw outputs in ignored artifact directories and returns concise evidence locations, assumptions and unresolved issues.
- **Verifier:** independently re-runs the manifest validator with file hashing, checks encoder immutability and split disjointness, recomputes tensor/logit error metrics against predeclared tolerances, inspects ONNX I/O/labels and verifies that paper scores are labeled external. The verifier reports specific failing checks; the integration owner resolves conflicts and accepts or blocks the gate.
- **Handoff packet:** original goal/constraints, bounded task/phase, allowed actions, artifact paths and revisions, acceptance checks and known open issues. A shared workspace or durable notes may hold evolving evidence, but a versioned manifest/raw artifact path is authoritative to avoid stale or conflicting state.
- **Bounded loop:** allow one revision attempt per failed gate, then escalate/replan with the recorded failure rather than iterating indefinitely.

### Main trade-off and simpler alternative

Serial execution limits throughput and can grow context, while verification adds overhead and can share the generator's blind spots. The simpler alternative is the same single agent self-checking with the automated tests; keep that for trivial edits. Use isolated branches or single-writer ownership if parallel edits ever touch shared configs; separate agent contexts are not filesystem or permission isolation.

### When to change the setup

- Add flat fan-out when two or more variants (e.g. ViT-B and ViT-L) or datasets can run independently against a frozen manifest/preprocessing/split protocol and outputs are isolated by path/branch.
- Add a bounded hierarchy only if distinct workstreams each need their own planning and integration over multiple workers (for example, a separate authorized 7B GPU reference track alongside CPU candidate work) and handoff overhead is justified.
- Reduce to one agent with direct checks if the candidate is blocked on license/weight access or only one variant is pursued.

## Integration and replanning

The packet was created before implementation. Any later requirement/design discovery must update requirements, plan and validation together with the reason and date. Roadmap/changelog status remains "specified only" until checks actually pass. No code or runtime behavior changes are part of this specification.
