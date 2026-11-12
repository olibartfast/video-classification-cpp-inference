# Technical stack

## Established runtime

Evidence: [CMakeLists.txt](../CMakeLists.txt), [presets](../CMakePresets.json), [runtime](../src/inference.cpp), [preprocessing](../src/video.cpp).

- C++20; CMake 3.24 or newer; Ninja release and core-test presets with project warnings as errors.
- OpenCV 4 decoding, sampling, resizing/cropping and tensor packing.
- ONNX Runtime CPU, private to the reusable runtime library; automatic SDK download is Linux x86-64, with an explicit SDK root supported. The configured SDK version is 1.19.2.
- Existing classifier contract: one float32 rank-5 batch-one input, explicit NTCHW/NCTHW/NTHWC layout and one float32 `[1, classes]` logits output. Labels are ordered checkpoint output classes.
- Existing checks: classification, video and synthetic CLI integration. Python is required by the synthetic CLI test, not the native application.

## Experiment boundary

Python, CUDA PyTorch and Roboflow inference-models belong to separate model experiments. They do not become native application dependencies. Pin source/model revisions and record the resolved environment; keep large weights, caches and secrets out of version control.

The [Colab packet](2026-11-12-colab-gpu-smoke/requirements.md) uses a public Cosmos reasoner with the real temporal adapter. The Colab notebook and Drive connector provide file storage; Drive does not execute GPU code. No GPU memory minimum or performance budget is validated yet.

## Cross-feature constraints

Preserve the CPU CLI while adding optional backends. Keep classifier logits, unscored generative spans and trained multilabel spans distinct. Validate exact checkpoint preprocessing instead of treating family defaults as universal. Record model/dataset license provenance and do not distribute example assets as though separate rights were established.

## Open decisions

First admitted real ONNX classifier, numeric parity thresholds, trained V-JEPA 2.1 package availability, and temporal integration transport details remain in their feature packets. No GPU backend for the C++ CLI has been selected.

Revision: 2026-11-12 — brownfield constitution; architectural changes are outside this documentation correction.
