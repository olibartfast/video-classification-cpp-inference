# Implementation and validation

## Target boundaries

- `video_classification`: public classification/video headers, C++20 and OpenCV usage requirements; decoding, sampling, preprocessing and ranking.
- `video_classification_runtime`: reusable ONNX classifier with a PImpl boundary; ONNX Runtime is private and does not appear in public headers.
- `inference_app`: CLI composition root, tensor/label contract checks and timings.
- Tests consume the production libraries. The CLI test constructs a tiny ONNX graph using the standard Python library and invokes the compiled C++ application; it does not need PyTorch, NumPy or ONNX Python packages.

The build is for build-tree consumption; install/package exports are not provided. CPU execution is the only implemented inference backend. An SDK root avoids downloads; automatic SDK acquisition currently supports Linux x86-64.

## Reference snapshots inspected locally

These are local source snapshots, not proof that their branches were freshly fetched:

| Repository | Local HEAD |
| --- | --- |
| neuriplo-tasks | e8c71504fb5ab9c0eaed99ed82d08532ca69a89b |
| huggingface-playground | 98dbfb5cb2161ea5ffa75e636fd73ac1e30cbce0 |
| rf-detr-cpp-inference | d02a5adcb1c9445cc0426301e52c0a389137b955 |

Preprocessing behavior follows the neuriplo-tasks video preprocessors. The application/build/run structure follows RF-DETR. The Python reference informed the six-family scope and the optional future HMDB51 path; no saved benchmark results are presented as results from this project.

## Reproducible checks

```bash
cmake -S . -B build -DONNXRUNTIME_ROOT=/home/oli/dependencies/onnxruntime-linux-x64-1.19.2 -DWERROR=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

The clean default fetch build also passed all three tests with WERROR enabled. Its CMake cache had an empty ONNXRUNTIME_ROOT and resolved ORT_INCLUDE/ORT_LIBRARY under build-fetch/_deps/ort_sdk-src, confirming that this run used the downloaded SDK. The BUILD_APP=OFF configuration built and passed both preprocessing tests.
Validated initially with GCC 13.3, OpenCV 4.6.0, ONNX Runtime 1.19.2 and Python 3.12.3. The synthetic classifier reduces clip values into three channel logits and verifies actual inference results, including RGB/layout correctness. These checks establish runtime mechanics, not model accuracy.

## Remaining model work

1. Export a real fine-tuned checkpoint with its labels and exact preprocessing contract.
2. Compare native C++ tensors/logits against the source processor/model on real clips. OpenCV interpolation need not equal PIL/torchvision.
3. For a controlled six-model HMDB51 comparison, train the same linear head on frozen encoder features, using identical official splits and training-only normalization statistics.
4. Export encoder, pooling, feature normalization and head together; preserve checkpoint revision and label mapping.
5. Compare CPU latency separately from decoding/preprocessing and accuracy; add GPU execution only after CPU parity.

Preliminary HMDB51 training scripts were parked at `/tmp/video-classification-hmdb51-draft` when C++ inference became the immediate priority. They are unfinished and not part of the validated application.
