# Action-recognition dataset shortlist

Research checked on 2026-11-03, starting from the [Hugging Face Papers with Code Space](https://huggingface.co/spaces/huggingface/paperswithcode) and its [Action Recognition task](https://paperswithcode.co/tasks/action-recognition). Dataset details below come from the publishers.

| Dataset | Use in this project | Source |
| --- | --- | --- |
| HMDB51 | First affordable six-model frozen-head experiment; use all three official splits | [Serre Lab release](https://huggingface.co/datasets/Serrelab/hmdb51/blob/main/README.md) |
| UCF101 | Broader general-action follow-up: 13,320 videos, 101 classes; preserve official group-separated splits | [UCF](https://www.crcv.ucf.edu/research/data-sets/ucf101/) |
| Something-Something V2 | Recommended temporal follow-up: 174 labels, 220,847 clips, fine-grained everyday-object interactions; evaluate on labeled validation rather than pretending hidden test labels are available | [Qualcomm](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) |
| EPIC-KITCHENS-100 | Later egocentric/robot-assistance direction: 100 hours, about 90K action segments; needs segment extraction and verb/noun handling | [Publisher](https://epic-kitchens.github.io/2026) |

Recommendation: HMDB51 first for implementation cost, then SSv2 to probe temporal discrimination. This is an engineering recommendation, not a claim about model rankings. Jester is another gesture-specific possibility ([publisher](https://www.qualcomm.com/developer/artificial-intelligence/datasets)).

For each experiment, keep the exact same ordered evaluation clips and class mapping across the six models. Use the same head training protocol, report frame counts/input sizes and upstream checkpoint supervision, and keep zero-shot and supervised results identifiable. Public checkpoint pretraining may overlap downstream datasets; frozen-head evaluation alone does not establish absence of pretraining overlap.

No dataset downloads or Brev instance provisioning have been started.

## Testing pot (unvalidated leads)

- 2026-11-12: [Roboflow action-recognition blog](https://roboflow.com/blog/action-recognition) (checked 2026-11-12). Announces Roboflow support for temporal action recognition with Cosmos 3 Edge and V-JEPA 2.1 over 16-second sliding windows. Demonstrates on three public procedural datasets: FMB robot manipulation (Luo et al., 2024), REASSEMBLE robot assembly (Sliwowski et al., 2025), and HA4M gear-train assembly (Cicirelli et al., 2022). Possible source of real-world assembly/manipulation test clips. Scope mismatch noted: the blog task is timeline segmentation with start/end times, while this repo classifies one uniformly sampled clip per invocation with no streaming/sliding-window output. Any use would need segment extraction to single-clip labels, plus exact preprocessing/head contracts. Not validated, no downloads started.

  Models from that post, added to this repo's pre-existing six-family test list (videomae, vivit, timesformer, pe_video, vjepa2, videoprism — see `README.md`, `configs/`, `src/video.cpp`):
  - V-JEPA 2.1 as `apiantonio/vjepa2.1-vit-base-384`: encoder-only port of Meta `vjepa2_1_vitb` (86.8M encoder + 22.9M predictor). `AutoModelForVideoClassification` exists but pooler + classifier are randomly initialized and must be trained first; the `video-classification` pipeline tag is discoverability only. Preprocessing is short-edge 384 + 384 center crop + ImageNet mean/std with antialiasing disabled to match `cv2.INTER_LINEAR`, which differs from this repo's built-in `vjepa2` default (short edge `crop*256/224`, e.g. 292 for 256 crop) — needs `--config` override, not the default. 64-frame clips at 384px are ~18K tokens, attention cost grows quadratically. Verdict: testable here only after training a head (e.g. HMDB51 probe) and exporting encoder + head as single rank-5 float32 logits ONNX per `src/inference.cpp:16-31`.
  - Cosmos 3 Edge as `nvidia/Cosmos3-Edge`: 4B Mixture-of-Transformers omni-model (autoregressive text + diffusion video/action), BF16-only, NVIDIA GPU runtime via vLLM-Omni/Diffusers. Inputs are text + image/video + action trajectories, outputs are video/action/text — not a single rank-5 float32 clip input with one `[1, num_classes]` logits output, so it fails this repo's contract in `src/inference.cpp:16-31`. Roboflow ID `nvidia/cosmos-3-edge-action-recognition` is API-only sliding-window timeline output. Verdict: not testable with `inference_app`; keep as external API reference only. No ONNX exports located, no downloads started.
