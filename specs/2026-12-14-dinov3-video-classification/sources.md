# Source evidence — DINOv3 video classification candidate

Checked on 2026-12-14. These references establish the external model behavior and release boundary; they are not local runtime, parity or accuracy results.

## Primary sources

- **Paper:** Siméoni et al., *DINOv3*, arXiv:2508.10104. Video classification protocol is described in §6.1.6 and Appendix §D.6; Table 6 reports top-1 accuracy for frozen-backbone attentive probes. Entry point: <https://arxiv.org/abs/2508.10104> (HTML checked: <https://arxiv.org/html/2508.10104>).
- **Official repository:** <https://github.com/facebookresearch/dinov3>, `main` checked at commit `6876159a11b4df116f30f667f8c9888617df0751`.
  - `MODEL_CARD.md` lists the backbone families and states video classification is supported "using a small 4-layer attentive probe"; listed released heads cover image classification, depth, detection, segmentation and DINO.txt.
  - `README.md` lists released backbones and selected heads; no released video attentive-probe checkpoint, training config or video classification entry point was found in the checked tree.
- **Model collection and weights:** <https://huggingface.co/collections/facebook/dinov3-68924841bd6b561778e31009>. Backbones are gated and use the `dinov3-license`; access requires license acceptance.
- **License:** <https://ai.meta.com/resources/models-and-libraries/dinov3-license/> (and repository `LICENSE.md`). Commercial use and redistribution have restrictions/obligations separate from this repository's MIT license; record the exact terms before distributing artifacts.

## Protocol facts extracted from the paper (§D.6, checked 2026-12-14)

- Training: select 16 frames at random temporal locations; shared spatial crop parameters per clip covering 40%–100% area; process each frame independently at 256×256; extract 16×16 patch features and discard CLS; linearly project patches to 1024 dimensions; concatenate to 4096 tokens; feed four self-attention blocks; parallel classifiers over listed learning rates and weight decays selected using a held-out 10% of training data.
- Inference: deterministic single clip takes first frame, last frame and uniformly spaced frames in between (16 total); crop largest center square and resize to 256×256; TTA averages predictions over 3 spatial and 2 temporal crops.
- Table 6 reports only ViT-7B/16 for DINOv3: UCF101 93.5 single / 93.5 TTA, SSv2 70.1 / 70.8, K400 87.8 / 88.2. V-JEPA 2 ViT-g/16 is listed as 94.0/93.8, 73.8/75.4 and 83.3/84.3 respectively. These are external paper results, not measurements from this repository, and use different datasets from the local HMDB-51 protocol.
- The paper does not publish a full standalone attentive-probe implementation in the checked repository; implementation details missing from §D.6 must be fixed and recorded before local training.

## Released image transform reference

The official README for LVD-1689M checkpoints specifies ImageNet evaluation preprocessing: `Resize((256, 256))` direct resize, `ToDtype(float32, scale=True)`, normalize mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`. This differs from the paper's video crop-then-resize recipe; both must be distinguished in the candidate manifest/parity run.

## Local repository evidence inspected

- Classifier contract: [src/inference.cpp](../../src/inference.cpp) requires single float32 rank-5 input, single float32 rank-2 logits output and rejects auxiliary encoder tokens.
- CLI shape/layout handling and family list: [src/main.cpp](../../src/main.cpp), [src/video.cpp](../../src/video.cpp), [README.md](../../README.md).
- Existing preprocessing overrides/config schema: [configs/videomae.json](../../configs/videomae.json) and `load_preprocess_config` in [src/video.cpp](../../src/video.cpp). A DINOv3 candidate can initially use `--config` overrides without adding a named family.
- Manifest/admission protocol: [experiment-admission.md](../../docs/validation/experiment-admission.md), [validate_experiment.py](../../scripts/validate_experiment.py), and the [model-validation packet](../2026-11-12-model-validation/requirements.md).
- Local repository commit at specification creation: `d17ab735ced473a30c318de4e3ea10e5f28e7b00` on `main`.

## Evidence limits

- No DINOv3 weights were downloaded; no license was accepted during specification creation.
- No official video probe checkpoint was located in the official release; if one is later published, D1/D2 must be revisited and its provenance pinned before use.
- Published video results cover only the 7B backbone on UCF101/SSv2/K400; smaller backbones on HMDB-51 are unvalidated until trained and tested here.
- This source inspection establishes feasibility and protocol constraints, not installation success, ONNX exportability, CPU latency, parity or accuracy.
