# First classifier candidate: VideoMAE Kinetics-400

This is a bounded real-checkpoint export and parity protocol for the first classifier artifact. It does not use HMDB clips or establish dataset accuracy. The selected candidate is the cached `MCG-NJU/videomae-base-finetuned-kinetics` checkpoint at immutable revision `488eb9a0565f257b32866000305c8178965eb9f6`; the checkpoint license is CC-BY-NC-4.0.

## Frozen protocol before execution

- Load only the local checkpoint snapshot with network access disabled. Verify `model.safetensors` SHA-256 `065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73`.
- Use the existing CPU environment at `/home/oli/repos/meta-quest3-lab/build/rfdetr-export-venv/bin/python`: PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, Transformers 5.14.1, ONNX 1.20.1, ONNX Runtime 1.21.0. The installed VideoMAE model, image-processor and image-processing-backend source files match SHA-256 hashes fetched from official Transformers revision `a08ace4bbd97e721c98751deec37d87b026acadc`. The installed wheel's full revision remains unverified: its installer is `uv` and it has no `direct_url.json`. See the ignored [source-provenance record](../../results/videomae-kinetics400/transformers-source-provenance.json).
- Export the checkpoint's embedded Kinetics-400 classifier as float32 ONNX, opset 17, fixed input `[1,16,3,224,224]` in NTCHW and output `[1,400]` logits. Use one CPU thread bound (`--threads 4` by default; the ONNX Runtime inter-op count is one).
- Compare source PyTorch and ONNX Runtime on the same deterministic normalized RGB tensor generated from seed 1729. This tensor fixture bypasses video decode and image preprocessing. Require finite logits, maximum absolute error `<= 1e-4`, mean absolute error `<= 1e-5`, and exact top-5 order.
- After the graph passes, run the same float32 tensor through the native CLI `--tensor` path. Require the same five class indices as source PyTorch and maximum softmax probability error `<= 1e-6`. Record the CLI stdout/stderr and their hashes. This is an exact-tensor classifier smoke, not a video or processor-parity check.
- The same-frame processor comparison uses predeclared maximum absolute tensor error `<= 0.05` and mean absolute error `<= 0.005`, exact shape `[1,16,3,224,224]`, NTCHW layout, RGB order and matching source-frame indices. The gate passes on the recorded local clip with max error `4.77e-7` and mean `7.26e-8`.
- Preserve the ordered 400 labels from the checkpoint's `id2label`. Verify graph structure, declared manifest, checkpoint/ONNX/labels checksums and label order. Source-to-ONNX, exact-tensor native, same-frame processor and real-clip smoke gates pass. The manifest validator still reports `admitted: false`; it does not promote a candidate automatically. No HMDB accuracy is claimed.

Before model construction, require the checkpoint `model.safetensors`, `config.json`, and `preprocessor_config.json` hashes to match the recorded values in the source. The exporter performs the legacy VideoMAE attention-bias conversion explicitly: each stored `q_bias` and `v_bias` is loaded into the current query/value linear bias, while key bias is zero as defined by the upstream attention implementation. It then requires a strict state-dictionary load with no missing or unexpected tensors and checks all 36 query/key/value projections against that legacy formula. The conversion counts and projection error are saved with the run evidence.

The exporter records source commit/head and hashes, and its strict load converts the checkpoint's stored query/value attention biases to the current architecture while setting key bias to zero. The source-code revision in the manifest identifies this repository's base commit.

## Run and artifacts

Run:

```bash
/home/oli/repos/meta-quest3-lab/build/rfdetr-export-venv/bin/python \
  scripts/export_videomae_classifier.py --threads 4
```

The script writes ignored local artifacts under `results/videomae-kinetics400/`: the exported ONNX graph, a checkpoint copy, labels, fixed input tensor, source and ONNX logits, native tensor-smoke logs, `manifest.json`, and `run.json`. Do not add the model weights or graph to version control. The manifest validator checks file hashes and labels while explicitly leaving admission false.

Run the same-frame processor and real-clip smoke with a local video:

```bash
/home/oli/repos/meta-quest3-lab/build/rfdetr-export-venv/bin/python \
  scripts/validate_videomae_video.py /path/to/local/video.mp4 \
  --output-dir results/videomae-video-smoke/<run-id>
```

The helper compiles `scripts/videomae_video_probe.cpp` against the project preprocessing implementation. It records the exact decoded frame count and sampled half-up indices; a second sequential decode checks the selected pixels. Selected PNGs are the same frames passed to `VideoMAEImageProcessor`, so source and C++ tensors are compared from identical decoded bytes.

## Remaining gates

## Recorded real-clip evidence

On 2026-11-13 the local clip `/home/oli/repos/llama.cpp/tools/mtmd/test-3.mp4` (SHA-256 `95a9776a0e7f8d6ab1ba67a31dbb09a4c04ffda3c853fd933624e3496fa970a5`) decoded as 240 frames. C++ selected `[0,16,32,48,64,80,96,112,127,143,159,175,191,207,223,239]`; an independent sequential decode confirmed every selected frame pixel exactly. The checkpoint processor source is the Transformers 5.14.1 `TorchvisionBackend`: RGB, shortest-edge resize to 224 with bilinear antialiasing, center crop 224, rescale by 1/255 and ImageNet mean/std. C++ uses the explicit checkpoint config with the corresponding bilinear antialias option. The same-frame tensor errors were max `4.7684e-7` and mean `7.2584e-8`, below the frozen thresholds.

On that processed tensor, source PyTorch and ONNX logits differed by max `1.6213e-5` and mean `2.2608e-6`, within the predeclared `1e-4`/`1e-5` limits, with identical top five `[292,24,100,11,38]`. The native video and tensor CLI each returned those same five IDs. Comparing the CLI probabilities with ONNX Runtime on the identical C++ tensor gave max error `8.3616e-7`, within `1e-6`; labels and probabilities were finite. Full arrays, frame hashes, stdout/stderr and executable/probe hashes are under ignored `results/videomae-video-smoke/test-3-aa-final/`.

The first no-antialias C++ comparison is preserved in `results/videomae-video-smoke/test-3/`; it failed the frozen tensor gate (max `0.52521`, mean `0.008741`). This identified the missing antialias behavior. The corrected implementation follows PyTorch's separable bilinear triangle-filter semantics, with signed 16-bit quantized coefficients and rounded uint8 horizontal/vertical passes. It is explicitly selected in the checkpoint config; existing family defaults are unchanged. The test suite includes downsample, crop, RGB and antialiased enlargement fixtures.

These checks establish one real-clip smoke only. They are not dataset accuracy or performance results. HMDB video acquisition, decode audit, accuracy, and full installed Transformers wheel provenance remain open; the manifest continues to say `admitted: false`.
