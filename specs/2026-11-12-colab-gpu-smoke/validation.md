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
| GV1–GV3 real runtime | Not executed. | No GPU generation, parsed results, timings or memory measurement exists. |
| GV5 product boundary | Passed for this correction, 2026-11-12. | Changed files are documentation only; native source, harness and notebook are unchanged. Existing dataset notes retain SHA-256 `53d32623aafbe4883997a206af2797dee75ed1018c2b751bd67999de3e835f18`. |
| GV6 runtime behavior | Defaults inspected; execution untested. | Colab defaults two seconds at four FPS; standalone ten seconds; duration cap nineteen seconds. |

The recorded provider errors are observations from this session's tool outputs. No raw cloud-log artifact was saved, so they are not presented as independently replayable logs.

## Deviations and completion gate

The harness and notebook preceded this corrected SDD packet. This is retrospective brownfield adoption, not proof that validation was specified before implementation. The first attempt to run after this correction must use GV1–GV6. The GPU phase remains in progress until the runtime evidence passes; notebook upload or syntax checks cannot close it.
