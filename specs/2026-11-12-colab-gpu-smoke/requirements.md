# Requirements — Colab Cosmos GPU smoke

Created: 2026-11-12. Branch: `docs/adopt-sdd-workflow` for retrospective SDD adoption. Roadmap: [phase 1](../roadmap.md). Constitution: [mission](../mission.md), [technical stack](../tech-stack.md).

## Goal

Run one public Cosmos 3 Edge clip through Roboflow's real zero-shot action-recognition adapter on an accessible GPU, and retain enough evidence to distinguish model loading, generated text, parsed spans and runtime failure.

## In scope and acceptance criteria

| ID | Requirement | Acceptance |
| --- | --- | --- |
| G1 | Use the pinned Roboflow implementation and public model revision, with matching source/model provenance. | Installed VCS commit equals `fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d`; model resolves to `5b590285c565623fb8a47c123708d27866b0564a`; downloaded artifacts and video hashes are saved. |
| G2 | Execute real CUDA generation with the Cosmos temporal adapter and preserve its raw response plus parsed spans. | Nonempty spans with valid inclusive sampled/source frame coordinates; empty parsed spans recorded as partial, exceptions as failed. Neither is promoted to success. |
| G3 | Capture reproducible environment and resource measurements. | Save GPU/driver, Python and resolved packages, dtype, sample rate/count, source indices, model-load/inference durations and peak allocated/reserved CUDA memory. Timings identify a single cold run. |
| G4 | Provide a self-contained Colab notebook in the user's Drive and persist evidence outside ephemeral storage. | Notebook embeds the exact harness, uses a GPU check and pinned installation, writes logs/results to `MyDrive/video-classification-validation/<UTC run ID>/`, and offers a results ZIP. Connector upload/readback confirms the notebook file. |
| G5 | Preserve the native CPU CLI and distinguish this smoke from trained temporal evaluation or accuracy measurement. | No native code/interface changes; no claim of trained V-JEPA validation, fixed-vocabulary accuracy, C++ GPU support or benchmark ranking. |
| G6 | Bound the first smoke and make failures visible. | Colab starts with two seconds at four FPS; standalone defaults to ten seconds. Maximum duration is nineteen seconds at four FPS. Dependency failures and inference failures retain diagnostic logs; no missing result is treated as success. |

## Out of scope

Training/provisioning a private V-JEPA 2.1 package, HMDB-51 probe comparisons, C++ ONNX exports, hosted API integration, warm benchmarks and production serving. These belong to [roadmap phases 2–5](../roadmap.md). The notebook does not add a temporal backend to the native CLI.

## Decisions and constraints

- User initially selected Brev, then switched to Colab after provider/credit failures. On 2026-11-13 the user resumed Brev and authorized one single-GPU instance; this supersedes Colab as the runtime for this smoke. The Drive notebook remains delivered, but its execution path is still available for separate validation.
- Use the public pretrained reasoner only; diffusion generation is not needed. Do not substitute the unrelated whole omni-model task for Roboflow's adapter.
- Reuse Colab's CUDA torch/torchvision with explicit installed-version constraints in an isolated environment; pin Transformers 5.15.0. Actual installation compatibility is unverified.
- The Drive connector can upload/read the notebook, not allocate or execute a Colab GPU. The user must start the Colab runtime; a saved notebook is not evidence of execution.
- No model/video assets or credentials enter the repository. The HF example is a transient unannotated smoke input; no accuracy truth or independent redistribution right is asserted.

## Dependencies and open questions

Evidence: [harness](../../scripts/cosmos3_action_smoke.py), [notebook](../../notebooks/cosmos3_roboflow_gpu_smoke.ipynb), [runbook](../../docs/validation/cosmos3-gpu-smoke.md), [pinned source evidence](../2026-11-12-model-validation/sources.md).

Open: which GPU Colab assigns, whether dependency resolution succeeds, actual peak memory, generated timeline quality, and whether a trained V-JEPA package becomes available. These need observed runtime output, not assumptions. No exact minimum VRAM or execution time is validated.

## Definition of done

G1–G6 have passing evidence in [validation](validation.md). Notebook delivery is complete; the real GPU smoke remains incomplete until execution returns a passing result and the evidence is inspected.
