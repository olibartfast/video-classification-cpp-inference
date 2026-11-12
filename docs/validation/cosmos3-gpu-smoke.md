# Cosmos 3 Edge GPU smoke test

This smoke test exercises Roboflow's pinned Cosmos 3 Edge action-recognition adapter on the public, pretrained zero-shot reasoner. It checks local model loading, CUDA generation, timestamp/span parsing, and resource use. It does not measure recognition accuracy. The adapter returns unscored free-text spans; an empty parsed span list is recorded as a partial result and exits with status 2.

The canonical SDD [requirements](../../specs/2026-11-12-colab-gpu-smoke/requirements.md), [plan](../../specs/2026-11-12-colab-gpu-smoke/plan.md), and [validation evidence](../../specs/2026-11-12-colab-gpu-smoke/validation.md) track this increment. This page is the execution runbook.

## Pinned inputs

- Roboflow `inference-models` implementation: commit [`fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d`](https://github.com/roboflow/inference/tree/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d), package version `0.39.8`.
- Base weights and bundled example clip: [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge) revision `5b590285c565623fb8a47c123708d27866b0564a`.
- The example clip is `assets/example_action_id_av_0_input.mp4` from that model repository. The script records its SHA-256. Its use here is a transient technical smoke input; no video rights or accuracy ground truth are asserted.
- NVIDIA Open Model License 1.1 applies to the base model weights. Check source terms separately before using the example clip beyond this smoke.

The Roboflow docs require CUDA or Apple Silicon for Cosmos 3 Edge and use BF16 where supported, falling back to FP16. The 4B reasoner is the only model loaded; the diffusion generator is not used. The zero-shot adapter sends one whole clip per call and caps untrained calls at 76 frames. The script therefore defaults to 10 seconds sampled at 4 FPS (40 frames). A 48 GB L40/RTX 6000 Ada is a conservative smoke-test choice with ample room for weights, video tokens, and generation cache; the source docs do not promise an exact minimum VRAM.

## Environment setup

### Google Colab

Open the [Colab GPU smoke notebook](https://colab.research.google.com/drive/1JwQuZJLTRMlbE410zQadGVAr5Y7j2vio), saved in the connected account's Colab Notebooks folder. Its repository copy is [notebooks/cosmos3_roboflow_gpu_smoke.ipynb](../../notebooks/cosmos3_roboflow_gpu_smoke.ipynb). Select a GPU runtime, run all cells, and authorize the Drive mount. It embeds the harness and saves outputs under `MyDrive/video-classification-validation/<UTC run ID>/`. The notebook starts with two seconds at four FPS to bound memory; this differs from the standalone script's ten-second default.

Notebook code cells passed syntax checks; dependency installation and GPU inference remain unexecuted. The Drive connector stores and reads files but cannot start Colab runtime execution.

### Standalone CUDA host

Use Python 3.12 and a CUDA-enabled PyTorch wheel. On a CUDA 12.8 host, one reproducible setup is:

```bash
python3.12 -m venv .venv-cosmos3-smoke
source .venv-cosmos3-smoke/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
python -m pip install \
  'inference-models @ git+https://github.com/roboflow/inference.git@fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d#subdirectory=inference_models' \
  transformers==5.15.0 huggingface-hub
```

The model repository is public and does not require a Roboflow API key. The checkpoint is roughly 9.2 GB on Hugging Face, so allow disk space for the cache and package environment. Record `nvidia-smi`, `python -m pip freeze`, and the Brev instance type with the result.

## Run

From the repository root:

```bash
python scripts/cosmos3_action_smoke.py \
  --output artifacts/cosmos3-smoke/result.json
```

The first run downloads the pinned checkpoint files and bundled video to the Hugging Face cache. The script hashes every downloaded file and captures the raw answer and reasoning, parsed timeline spans (including their sampled and source-frame indices), source video hash, model and installed library revisions, CUDA environment, model-load and inference durations, and PyTorch peak allocated/reserved GPU memory. It writes the same JSON to stdout and the output path. The run fails if the installed Roboflow source commit differs from the pin. Do not commit cached model/video files or tokens.

To use another local clip, supply `--video path/to/clip.mp4`; provide a clip with at least one visible action if expecting nonempty spans. Keep its duration at or below 19 seconds for the untrained model's 76-frame/4-FPS limit.

## Interpretation

- Exit 0 with nonempty, in-range parsed spans means the local Roboflow adapter completed a real CUDA zero-shot action inference.
- Exit 2 with `partial_empty_spans` means generation ran but the adapter returned no parseable spans. Inspect `raw_response`; do not treat model loading alone as a successful inference.
- Any exception or absent output file is a failed smoke. Preserve its log and environment details for diagnosis.
- The result is not a benchmark or accuracy claim. The example clip has no verified annotation in this workflow, and zero-shot captions are not constrained to a class vocabulary.

Source contracts: [Roboflow Cosmos 3 Edge model docs](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/docs/models/cosmos3.md), [pinned action adapter](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/inference_models/models/cosmos3/cosmos3_action_recognition.py), and [pinned reasoner loader](https://github.com/roboflow/inference/blob/fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d/inference_models/inference_models/models/cosmos3/cosmos3_reasoner_hf.py).
