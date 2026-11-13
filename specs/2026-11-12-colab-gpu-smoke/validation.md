# Validation — Colab Cosmos GPU smoke

## Checks defined before the next runtime attempt

| Check | Requirement | Procedure | Passing observation |
| --- | --- | --- | --- |
| GV1 — Provenance | G1 | Read installed VCS commit and resolved HF revision in `result.json`; compare hashes of model/video files with the recorded run artifacts. | Pins match; all loaded assets have recorded checksums. |
| GV2 — Actual action inference | G2 | Read `status.json`, `result.json` and raw response; inspect every span's sampled/source coordinates. | Exit 0, `success`, nonempty parseable spans, valid inclusive indices. Empty spans stay partial (exit 2); absent result/exception stays failed. |
| GV3 — Environment and resources | G3 | Inspect `pip-freeze.txt`, GPU details, result environment, load/inference seconds and peak bytes. | Required fields are present and correspond to the observed GPU. No warmed performance claim is made from one cold run. |
| GV4 — Notebook delivery | G4 | Read Drive metadata and compare local notebook syntax/embedded harness. After execution inspect the persistent run folder and ZIP. | Notebook exists in the observed Colab folder, source matches; runtime outputs persist after execution. |
| GV5 — Product boundary | G5 | Review changed file list and result wording. | Native runtime unchanged; no fabricated accuracy, trained V-JEPA result or C++ GPU support. |
| GV6 — Bounded execution and errors | G6 | Inspect notebook defaults, GPU prerequisite and installation/inference diagnostics; run the two-second smoke before increasing duration. | Four-FPS sample bounds hold and failure logs remain available. Runtime failure-path behavior is not claimed tested until observed. |

## Static procedure

Run `git diff --check` and `python3 -m py_compile scripts/cosmos3_action_smoke.py`. Parse the notebook JSON, compile every Python code cell, assert all execution outputs are empty, extract the embedded `HARNESS` assignment and compare it byte-for-byte with the standalone script. These checks require no model import, downloads or GPU.

## Runtime procedure

Open the [verified Drive notebook](https://colab.research.google.com/drive/1JwQuZJLTRMlbE410zQadGVAr5Y7j2vio), choose a GPU runtime, run all cells and authorize Drive. The notebook writes `install.log`, `pip-freeze.txt`, `nvidia-smi.txt`, `inference.log`, `status.json`, and (when inference reaches serialization) `result.json` under `MyDrive/video-classification-validation/<UTC run ID>/`. Installation failure can stop later cells; its log is still on Drive.

For a separate CUDA host, the equivalent inference invocation after installing the pinned runtime is:

```bash
python scripts/cosmos3_action_smoke.py --duration-seconds 2 --output artifacts/cosmos3-smoke/result.json
```

Expected success: exit 0 and a nonempty valid span list. Exact generation wording and span count are not fixed ground truth.

## Evidence log — 2026-11-12

| Check / event | Result | Observed evidence |
| --- | --- | --- |
| Brev initial inventory | Observed empty. | `brev ls --json`: `workspaces: null`; Connect nodes: `[]`. |
| RTX 6000 Ada provisioning | Failed before SSH. | Workspace `video-action-smoke` entered FAILURE/UNHEALTHY; reset returned `Internal Server Error`. User authorized deletion; deletion command completed. |
| L40S replacement | Blocked by credits. | `Insufficient credits to fund 30 minutes of runtime.` No inference started. |
| Provider replan | User selected Colab. | Explicit user instruction to switch and use the Google Drive connector. |
| GV4 notebook upload/readback | Delivery passed; persistence of runtime outputs untested. | Drive file `1JwQuZJLTRMlbE410zQadGVAr5Y7j2vio`, MIME `application/vnd.google.colaboratory`, verified parent Colab Notebooks folder `1SLpy6-3GqCYCv3j6sCw73dJGZW8azlN5`. |
| Static syntax/whitespace | Passed again, 2026-11-12. | `python3 -m py_compile scripts/cosmos3_action_smoke.py` and `git diff --check` exit 0. All five notebook code cells compile, embedded harness matches byte-for-byte and outputs are empty. |
| GV1–GV3 real runtime | Passed on Brev, 2026-11-13. | Corrected run `20261112T235521Z` is retained in [`results/cosmos3-smoke/20261112T235521Z`](../../results/cosmos3-smoke/20261112T235521Z/). Both Roboflow commits match `fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d`; model revision is `5b590285c565623fb8a47c123708d27866b0564a`; 18 model files and the video have SHA-256 entries. Status is `success`, with one nonempty in-range span. |
| GV4 notebook delivery | Delivery passed; Colab runtime persistence remains untested. | The notebook is in the connected Drive folder as recorded above. The successful runtime evidence is persisted locally in the ignored results directory; the Colab notebook was not executed. |
| GV5 product boundary | Passed, 2026-11-13. | Changes are limited to the harness's response recorder, its embedded notebook copy, and validation/roadmap records. No native C++ runtime, trained V-JEPA result, fixed-vocabulary accuracy, or GPU backend claim was added. |
| GV6 bounded execution and errors | Passed for the corrected Brev run. | The run requested two seconds at 4 FPS and sampled eight frames. The first instrumented run and Brev CLI's automatic retry are retained as partial results; a missing-harness preflight mock also wrote a failed `status.json`. Install-failure behavior was not exercised. |
| GV1–GV3 rerun on L40 | Passed on Brev, 2026-11-13 evening. | Independent rerun on `hyperstack_L40` (see below): exit 0, `success`, one valid span, pinned commit/revision match, same video SHA-256. Remote results were deleted with the instance; the run record below is the evidence. |

## Brev runtime evidence — 2026-11-13

The user resumed Brev and authorized one instance. The created instance was `massedcompute_A6000_base` (MassedCompute via Shadeform), one RTX A6000 with 48 GB VRAM, 24 GB host RAM, 256 GB disk, at $0.684/hour. It became SSH-accessible after initial unhealthy/building status; one reset attempt returned `Internal Server Error`. The instance remains provisioned. No second instance was created.

The first generation returned a JSON timeline under `thinking` and an empty `answer`. The harness had forced `return_thinking=True` in a wrapper around `prompt_video`, changing the return value consumed by the adapter. The pinned adapter reads the response's `answer`; with the forced flag, the reasoner placed untagged JSON in `thinking` and returned an empty answer. The first run and Brev CLI's automatic retry are retained as `partial_empty_spans` under [`20261112T234645Z`](../../results/cosmos3-smoke/20261112T234645Z/) and [`20261112T235228Z`](../../results/cosmos3-smoke/20261112T235228Z/). The recorder was corrected to preserve the adapter's original kwargs and capture its normal response. No thinking text was promoted into spans.

The corrected run used Python 3.12.16, PyTorch `2.8.0+cu128`, Transformers `5.15.0`, and OpenCV `5.0.0`; `pip check` found no broken requirements. The RTX A6000 used BF16. The example video SHA-256 is `ff205f86ae169031c0e12c8c6bc8aabe24aeb44b84a16cba977669b29912f5fc`. Eight sampled frames map to source indices `[0, 2, 5, 8, 10, 12, 15, 18]`. The parsed span covers sampled frames 0–7 and source frames 0–18. Model load took 3.812 seconds and inference took 7.159 seconds. Peak allocated/reserved CUDA memory was 6.67/7.30 GiB; these peaks cover inference after the harness reset counters, with the loaded model resident, and do not measure the load peak. This was one cold run, not a benchmark or accuracy evaluation.

The corrected local harness SHA-256 is `6794e464cbe24555bd34cb9e1f3384a5f8f0cf52ea1563bcf93be562cae88b5e`; the result folder also records that hash and the exact pins. The actual output and logs are retained under `results/cosmos3-smoke/20261112T235521Z/`. Provider provisioning/reset outputs were observed in the session but were not saved as raw Brev logs.

## Brev L40 rerun — 2026-11-13 evening

The user authorized one NVIDIA Brev instance for all three pending tests (Cosmos smoke, VideoMAE parity, C++ build). The created instance was `video-vc-test`, type `hyperstack_L40` (Hyperstack via Shadeform), one L40 with 48 GB VRAM at $1.20/hour. It was deleted in the same session after the runs; no idle instance was left. Remote result directories were deleted with it; the run record below is the evidence, plus a local copy of the smoke `result.json` (5,683 bytes).

Remote setup fixes, all observed on the box: system cmake was 3.22.1, below the repo minimum 3.24 (`CMakeLists.txt:1`) and unable to read preset version 5, so cmake 4.4.4 was installed via pip; `python3.10-venv` was installed via apt before creating virtualenvs; the adapter was installed from the runbook URL `roboflow/inference.git@fad10bfc...#subdirectory=inference_models` (a `roboflow/inference-models.git` URL fails: no such repository); and `inference-models` 0.39.8 pulled torch 2.14.1 (CUDA 13), which the 570.195.03 driver cannot initialize (max CUDA 12.8), so torch was force-reinstalled to `2.8.0+cu128`/`torchvision 0.23.0`, after which `torch.cuda.is_available()` was true.

Test 3 (C++ build): configure passed, build 11/11, `ctest --preset release` 3/3 passed in 3.80 seconds (`classification`, `video`, `cli_smoke`).

Test 2 (VideoMAE parity): `.venv-videomae` with torch `2.11.0+cu128` and Transformers `5.14.1`. `export_videomae_classifier.py` exited 0; native tensor fixture top-5 `[143, 201, 278, 358, 148]` matched source with max probability error `1.3e-08`. `validate_videomae_video.py` exited 0 with status `completed` on a remote-generated 240-frame MP4 (320x240 mp4v); all gates true (processor parity, source/ONNX, top-5 agreement, both probability gates, tensor/video agreement).

Test 1 (Cosmos smoke): `.venv-cosmos` with torch `2.8.0+cu128`, Transformers `5.15.0`, `inference-models` 0.39.8. `scripts/cosmos3_action_smoke.py --duration-seconds 2` exited 0 with status `success` and one span covering sampled frames 0–7 and source frames 0–18. Installed and required Roboflow commits both match `fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d`; model revision is `5b590285c565623fb8a47c123708d27866b0564a`; example video SHA-256 is `ff205f86ae169031c0e12c8c6bc8aabe24aeb44b84a16cba977669b29912f5fc`; eight sampled frames map to source indices `[0, 2, 5, 8, 10, 12, 15, 18]`. Load took 2.3005 seconds and inference 4.5492 seconds. Peak allocated/reserved CUDA memory was 7165832192/7834959872 bytes. Environment: Python 3.10.12, `torch_cuda` 12.8, OpenCV 4.14.0, `NVIDIA L40, 570.195.03, 49140 MiB`. One cold run, not a benchmark or accuracy evaluation.

## Deviations and completion gate

The harness and notebook preceded this corrected SDD packet. This is retrospective brownfield adoption, not proof that validation was specified before implementation. The first attempt to run after this correction must use GV1–GV6. The GPU phase remains in progress until the runtime evidence passes; notebook upload or syntax checks cannot close it.
