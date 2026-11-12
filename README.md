# Video Classification C++ Inference

Native C++20 clip classification with ONNX Runtime CPU and OpenCV. The command-line workflow follows [rf-detr-cpp-inference](https://github.com/olibartfast/rf-detr-cpp-inference): supply a model, input video and ordered labels file.

Implemented preprocessing families: **VideoMAE, ViViT, TimeSformer, PE Video, V-JEPA 2 and VideoPrism**. All decoding, frame sampling, preprocessing, inference and top-k ranking run in C++. No Python is required to run the application.

## Build

On Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y cmake ninja-build libopencv-dev python3
cmake --preset release
cmake --build --preset release --parallel 2
ctest --preset release
```

Linux x86-64 builds automatically download ONNX Runtime CPU 1.19.2. To use an existing SDK:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-sdk -DWERROR=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Python is used only by the dependency-free synthetic CLI integration test. Set `BUILD_TESTING=OFF` for a build without Python. Set `BUILD_APP=OFF` to build preprocessing and its tests without ONNX Runtime.

## Run

```bash
./build-release/inference_app model.onnx video.mp4 labels.txt --family videomae
./build-release/inference_app model.onnx video.mp4 labels.txt --family vivit --repeat 10
./build-release/inference_app model.onnx video.mp4 labels.txt --family timesformer --top-k 3
./build-release/inference_app model.onnx video.mp4 labels.txt --family pe_video
./build-release/inference_app model.onnx video.mp4 labels.txt --family vjepa2 --layout NCTHW
./build-release/inference_app model.onnx video.mp4 labels.txt --family videoprism --layout NTHWC
```

**Choose the layout from your exported graph.** The last two examples illustrate alternatives; layouts vary with the exporter. The default is `NTCHW`, matching the neuriplo-tasks contract. There is no family-based layout guessing.

Output is TSV: class index, label, softmax probability. Timings go to stderr and separate decode/preprocessing from average CPU inference, with one untimed warmup. Model loading is excluded. One invocation classifies one clip sampled uniformly over the whole video; streaming/sliding-window predictions and annotated video output are not implemented.

## Model contract

- One float32 rank-5 input, batch size one. Supported layouts: `NTCHW`, `NCTHW`, `NTHWC`.
- Spatial dimensions must be fixed. A dynamic batch axis resolves to one; a dynamic temporal axis requires `--frames N`.
- One float32 logits output `[1, number_of_classes]`.
- One nonempty label per line, in exactly the checkpoint output order.
- Auxiliary masks/text embeddings must be baked into the exported graph. PE fixed-vocabulary exports must include video/text scoring.
- Base encoders need a classification head. A rank-2 embedding cannot be distinguished from logits by shape alone: only supply graphs whose output is known to be class logits.

Models and trained heads are not bundled. The six-family runtime support does not establish that six comparable pretrained heads are available. HMDB51 training is a separate next step.

## Preprocessing

Family defaults follow the supplied [neuriplo-tasks reference](https://github.com/olibartfast/neuriplo-tasks/tree/develop/include/neuriplo/tasks/video_classification).

| Family | Spatial transform | Scaling / normalization |
| --- | --- | --- |
| VideoMAE | Direct resize | /255, ImageNet mean/std |
| ViViT | Short edge 256, center crop | /127.5 - 1, ImageNet mean/std |
| TimeSformer | Short edge 224, center crop | /255, mean .45, std .225 |
| PE Video | Direct resize | /255, mean/std .5 |
| V-JEPA 2 | Short edge crop-height × 256/224, center crop | /255, ImageNet mean/std |
| VideoPrism | Direct bicubic resize | /255, no normalization |

Dimensions and frame counts come from the ONNX input, not hardcoded family sizes. Frames convert BGR to RGB before packing. Decoding makes two sequential passes: count decodable frames, then retain uniformly sampled frames. Short clips repeat sampled frames; no random seeking or full-video frame buffer is used. The sampler includes both endpoints and rounds half upward.

Defaults are reference-compatible settings, **not universal Hugging Face processor defaults**. Checkpoint settings, resize kernels, temporal policies and crop rounding can differ. Validate against the source processor before making accuracy claims. Override all preprocessing fields with:

```bash
./build-release/inference_app model.onnx video.mp4 labels.txt \
  --family videomae --config configs/videomae.json
```

The JSON schema is illustrated in [configs/videomae.json](configs/videomae.json). Interpolation 1 is OpenCV bilinear, 2 is bicubic. `shortest_edge: 0` means direct resize; positive values enable aspect-preserving resize then center crop. The V-JEPA 2 example JSON uses a 256 crop (short edge 292); the built-in default computes it from the actual crop.

For an exactly preprocessed external tensor, use little-endian float32 in model layout:

```bash
./build-release/inference_app model.onnx clip.f32 labels.txt --tensor --layout NTCHW
```

## Validation and next work

Local validation covers stable softmax, input validation, all six normalization families, channel/layout packing, center cropping, short-clip sampling, MJPEG video decoding, and synthetic ONNX CLI inference across all six families and three layouts. Tests also exercise dynamic frames, missing input, malformed tensors, incorrect labels, invalid options and encoder-token rejection.

**Real-model export/parity, dataset accuracy, GPU backends and six-model benchmarks remain unvalidated.** CI configuration is included; hosted CI has not been run in this workspace.

See [docs/design.md](docs/design.md) for source snapshots, library boundaries and remaining work, and [docs/datasets.md](docs/datasets.md) for the dataset shortlist.

The project constitution, roadmap, and dated feature packets are in [specs/](specs/README.md). See the [Colab GPU validation packet](specs/2026-11-12-colab-gpu-smoke/requirements.md) for the prepared notebook and pending runtime checks.
