# Mission — video classification C++ inference

## Problem and audience

Developers need a native, auditable way to classify video clips with exported action-recognition models and verify that preprocessing and predictions agree with their source frameworks.

## Product promise

Provide a C++20 command-line path from video decoding to ranked class probabilities using explicit model, label and preprocessing contracts. Extend model coverage through reproducible evidence, and treat temporal action recognition as a separate output contract.

## Success criteria

- Existing clip classification remains buildable and testable without Python at application runtime.
- Real model support is established by a matched head, ordered labels, processor/logit parity and real-clip results.
- A result records immutable model/code revisions and distinguishes synthetic mechanics, real inference, accuracy and performance.

## Product boundaries

Never present embeddings or timeline spans as classifier logits, borrowed upstream scores as local results, or a prepared notebook as completed GPU inference. Do not infer compatibility from a model family name.

Revision: 2026-11-12 — reconstructed from the existing README/code and adopted SDD workflow.
