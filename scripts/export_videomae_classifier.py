#!/usr/bin/env python3
"""Export and compare the cached VideoMAE Kinetics-400 classifier on CPU.

The deterministic input is a tensor fixture, not a video or accuracy sample.
All model loading is offline; this script never downloads a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import re
from pathlib import Path
from typing import Any


MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"
MODEL_REVISION = "488eb9a0565f257b32866000305c8178965eb9f6"
MODEL_SHA256 = "065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73"
CONFIG_SHA256 = "6d3c7afb3d1430fa478757425cc9be2fcc50a17bfbf58921e8a9e65bb3b5c568"
PROCESSOR_SHA256 = "c3aa722f22a7ff0d234d407862025fe47672f74f46f92c91f757f7a7354107c2"
TRANSFORMERS_REVISION = "a08ace4bbd97e721c98751deec37d87b026acadc"
SEED = 1729
MAX_ABS_TOLERANCE = 1e-4
MEAN_ABS_TOLERANCE = 1e-5
ACTIVE_OUTPUT: Path | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def git_worktree_dirty(root: Path) -> bool:
    return bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip())


def _run() -> int:
    global ACTIVE_OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path.home() / ".cache/huggingface/hub/models--MCG-NJU--videomae-base-finetuned-kinetics/snapshots/" / MODEL_REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("results/videomae-kinetics400"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native-executable", type=Path, default=Path("build-release/inference_app"))
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 32:
        parser.error("--threads must be between 1 and 32")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ACTIVE_OUTPUT = output
    (output / "run.json").write_text(json.dumps({
        "status": "running", "candidate_id": "videomae-base-finetuned-kinetics400",
        "scope": "deterministic tensor fixture only; no video inference",
    }, indent=2) + "\n", encoding="utf-8")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForVideoClassification

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    snapshot = args.snapshot.resolve(strict=True)
    weight_path = snapshot / "model.safetensors"
    config_path = snapshot / "config.json"
    processor_path = snapshot / "preprocessor_config.json"
    for path in (weight_path, config_path, processor_path):
        if not path.is_file():
            raise RuntimeError(f"required cached model file is missing: {path}")
    if sha256(weight_path) != MODEL_SHA256:
        raise RuntimeError("cached checkpoint SHA-256 differs from the declared revision")
    if sha256(config_path) != CONFIG_SHA256 or sha256(processor_path) != PROCESSOR_SHA256:
        raise RuntimeError("cached config or processor SHA-256 differs from the declared candidate")

    checkpoint_copy = output / "model.safetensors"
    if not checkpoint_copy.exists():
        shutil.copyfile(weight_path, checkpoint_copy)
    if sha256(checkpoint_copy) != MODEL_SHA256:
        raise RuntimeError("copied checkpoint SHA-256 mismatch")

    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForVideoClassification.from_config(config).cpu()
    checkpoint = load_file(str(weight_path), device="cpu")
    renamed_biases = 0
    zeroed_key_biases = 0
    for key in list(checkpoint):
        match = re.fullmatch(r"videomae\.encoder\.layer\.(\d+)\.attention\.attention\.(q_bias|v_bias)", key)
        if not match:
            continue
        layer, legacy_name = match.groups()
        projection = "query" if legacy_name == "q_bias" else "value"
        checkpoint[f"videomae.encoder.layer.{layer}.attention.attention.{projection}.bias"] = checkpoint.pop(key)
        renamed_biases += 1
    for layer in range(config.num_hidden_layers):
        key_bias = f"videomae.encoder.layer.{layer}.attention.attention.key.bias"
        value_bias = f"videomae.encoder.layer.{layer}.attention.attention.value.bias"
        if key_bias not in checkpoint:
            checkpoint[key_bias] = torch.zeros_like(checkpoint[value_bias])
            zeroed_key_biases += 1
    if renamed_biases != 2 * config.num_hidden_layers or zeroed_key_biases != config.num_hidden_layers:
        raise RuntimeError(f"unexpected legacy attention bias layout: renamed={renamed_biases}, zeroed_key={zeroed_key_biases}")
    loaded = model.load_state_dict(checkpoint, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"strict weight load reported key mismatch: {loaded}")
    probe_generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    projection_probe = torch.randn((2, 5, config.hidden_size), generator=probe_generator)
    projection_max_abs = 0.0
    projection_count = 0
    with torch.inference_mode():
        for layer_index, layer in enumerate(model.videomae.encoder.layer):
            prefix = f"videomae.encoder.layer.{layer_index}.attention.attention."
            for projection, bias_name in (("query", "q_bias"), ("key", None), ("value", "v_bias")):
                linear = getattr(layer.attention.attention, projection)
                legacy_bias = torch.zeros_like(linear.weight[:, 0]) if bias_name is None else checkpoint[f"{prefix}{projection}.bias"]
                reference = torch.nn.functional.linear(projection_probe, linear.weight, legacy_bias)
                actual = linear(projection_probe)
                projection_max_abs = max(projection_max_abs, float((reference - actual).abs().max()))
                projection_count += 1
    if projection_count != 3 * config.num_hidden_layers or projection_max_abs != 0.0:
        raise RuntimeError(f"legacy attention projection equivalence failed: count={projection_count}, max_abs={projection_max_abs}")
    del checkpoint
    model.eval()
    if getattr(model.config, "num_frames", None) != 16 or model.config.num_labels != 400:
        raise RuntimeError("cached model config differs from the declared 16-frame, 400-class candidate")

    # A fixed normalized RGB tensor provides the identical input to both runtimes.
    # It does not pass through video decoding or the image processor.
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    rgb = torch.rand((1, 16, 3, 224, 224), generator=generator, dtype=torch.float32)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)
    tensor = ((rgb - mean) / std).contiguous()
    tensor_path = output / "tensor-fixture.f32"
    tensor.numpy().astype("<f4", copy=False).tofile(tensor_path)

    class LogitsOnly(torch.nn.Module):
        def __init__(self, wrapped: torch.nn.Module):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, video: torch.Tensor) -> torch.Tensor:
            return self.wrapped(pixel_values=video).logits

    model_path = output / "classifier.onnx"
    with torch.inference_mode():
        source_logits = LogitsOnly(model)(tensor).cpu().numpy()
        torch.onnx.export(
            LogitsOnly(model), (tensor,), str(model_path),
            input_names=["video"], output_names=["logits"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph)
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(f"ONNX graph must have exactly one input/output; found {len(inputs)}/{len(outputs)}")
    if inputs[0].name != "video" or inputs[0].type != "tensor(float)" or inputs[0].shape != [1, 16, 3, 224, 224]:
        raise RuntimeError(f"unexpected ONNX input contract: {inputs[0].name}, {inputs[0].type}, {inputs[0].shape}")
    if outputs[0].name != "logits" or outputs[0].type != "tensor(float)" or outputs[0].shape != [1, 400]:
        raise RuntimeError(f"unexpected ONNX output contract: {outputs[0].name}, {outputs[0].type}, {outputs[0].shape}")
    onnx_logits = session.run(["logits"], {"video": tensor.numpy()})[0]
    np.save(output / "source-logits.npy", source_logits)
    np.save(output / "onnx-logits.npy", onnx_logits)
    if source_logits.shape != (1, 400) or onnx_logits.shape != (1, 400):
        raise RuntimeError(f"unexpected logits shape: source={source_logits.shape}, onnx={onnx_logits.shape}")
    if not np.isfinite(source_logits).all() or not np.isfinite(onnx_logits).all():
        raise RuntimeError("source or ONNX logits contain non-finite values")
    difference = np.abs(source_logits - onnx_logits)
    source_top = np.argsort(-source_logits[0], kind="stable")
    onnx_top = np.argsort(-onnx_logits[0], kind="stable")
    max_abs = float(difference.max())
    mean_abs = float(difference.mean())
    gate_failures = []
    if max_abs > MAX_ABS_TOLERANCE or mean_abs > MEAN_ABS_TOLERANCE:
        gate_failures.append("source_onnx_numeric_tolerance")
    if not np.array_equal(source_top[:5], onnx_top[:5]):
        gate_failures.append("source_onnx_top5_agreement")

    labels_by_id = {int(key): label for key, label in model.config.id2label.items()}
    labels = [labels_by_id[index] for index in range(model.config.num_labels)]
    labels_path = output / "labels.txt"
    labels_path.write_text("".join(f"{label}\n" for label in labels), encoding="utf-8")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1,
        "candidate_id": "videomae-base-finetuned-kinetics400",
        "evaluation_mode": "pretrained_classifier",
        "checkpoint": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "source_code": {"repository": "https://github.com/olibartfast/video-classification-cpp-inference", "revision": git_revision(Path(__file__).resolve().parents[1])},
        "processor": {
            "name": "VideoMAEImageProcessor",
            "source": MODEL_ID,
            "revision": MODEL_REVISION,
            "color_space": "RGB",
            "settings": {
                "resize": {"shortest_edge": processor["size"], "interpolation": "PIL bilinear"},
                "center_crop": [224, 224],
                "rescale": 1.0 / 255.0,
                "mean": processor["image_mean"],
                "std": processor["image_std"],
            },
        },
        "temporal": {"frame_count": 16, "sampling": f"synthetic fixed tensor generator seed {SEED}; no video sampling", "rounding": "not applicable to tensor fixture"},
        "pooling": {"method": "mean pooling in checkpoint architecture"},
        "head": {"status": "pretrained", "type": "embedded Kinetics-400 linear classification head", "provenance": MODEL_ID, "embedded": True},
        "classes": labels,
        "artifacts": {
            "onnx": {"path": "classifier.onnx", "sha256": sha256(model_path)},
            "labels": {"path": "labels.txt", "sha256": sha256(labels_path)},
            "checkpoint": {"path": "model.safetensors", "sha256": sha256(checkpoint_copy)},
        },
        "graph": {
            "layout": "NTCHW",
            "input": {"name": "video", "dtype": "float32", "shape": [1, 16, 3, 224, 224]},
            "output": {"name": "logits", "dtype": "float32", "shape": [1, 400], "semantics": "logits"},
        },
        "pretraining": {
            "source": "Kinetics-400 supervised checkpoint",
            "dataset": "Kinetics-400",
            "overlap": "unknown",
            "notes": "Pretrained classifier smoke only; no HMDB result. Checkpoint license is CC-BY-NC-4.0. Run records exporter SHA and installed Transformers module hash; its source commit is declared but not independently verified.",
        },
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    project_root = Path(__file__).resolve().parents[1]
    validator = subprocess.run(
        [sys.executable, str(project_root / "scripts/validate_experiment.py"), "manifest", str(manifest_path), "--verify-files"],
        check=False, capture_output=True, text=True,
    )
    if validator.returncode != 0:
        raise RuntimeError(f"manifest admission declaration check failed:\n{validator.stdout}{validator.stderr}")
    manifest_report = json.loads(validator.stdout)
    if manifest_report["admitted"] or not manifest_report["files_verified"]:
        raise RuntimeError("manifest validation did not produce the expected verified-but-unadmitted result")

    run: dict[str, Any] = {
        "status": "source_onnx_parity_passed_tensor_fixture_only" if not gate_failures else "source_onnx_parity_failed",
        "candidate_id": manifest["candidate_id"],
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "transformers_version": transformers.__version__,
        "transformers_source_revision_declared": TRANSFORMERS_REVISION,
        "transformers_source_revision_verified": False,
        "transformers_modeling_videomae_sha256": sha256(Path(transformers.__file__).resolve().parent / "models/videomae/modeling_videomae.py"),
        "checkpoint_config_sha256": CONFIG_SHA256,
        "checkpoint_processor_config_sha256": PROCESSOR_SHA256,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "torch_intra_op_threads": torch.get_num_threads(),
        "onnxruntime_intra_op_threads": session_options.intra_op_num_threads,
        "onnxruntime_inter_op_threads": session_options.inter_op_num_threads,
        "project_head": git_revision(project_root),
        "project_worktree_dirty": git_worktree_dirty(project_root),
        "exporter_tracked_by_git": bool(subprocess.run(["git", "-C", str(project_root), "ls-files", "--error-unmatch", str(Path(__file__).resolve().relative_to(project_root))], capture_output=True).returncode == 0),
        "exporter_sha256": sha256(Path(__file__).resolve()),
        "tensor_shape": list(tensor.shape),
        "tensor_dtype": "float32",
        "tensor_layout": "NTCHW",
        "tensor_seed": SEED,
        "tensor_sha256": sha256(tensor_path),
        "legacy_bias_conversion": {"renamed_query_and_value_bias_tensors": renamed_biases, "zero_key_biases_by_architecture": zeroed_key_biases, "strict_state_dict_load": True},
        "legacy_projection_equivalence": {"projection_count": projection_count, "max_abs_error": projection_max_abs, "exact": projection_max_abs == 0.0},
        "source_onnx_max_abs_error": max_abs,
        "source_onnx_mean_abs_error": mean_abs,
        "top1_agreement": bool(source_top[0] == onnx_top[0]),
        "top5_agreement": bool(np.array_equal(source_top[:5], onnx_top[:5])),
        "thresholds": {"max_abs_le": MAX_ABS_TOLERANCE, "mean_abs_le": MEAN_ABS_TOLERANCE, "exact_top5": True},
        "manifest_report": manifest_report,
        "real_video_preprocessing_parity": "pending",
        "native_video_smoke": "pending",
        "native_tensor_fixture_smoke": "pending",
        "hmdb_split_audit": "pending",
        "accuracy_evaluation": "not performed",
    }
    native_executable = args.native_executable.resolve()
    if native_executable.is_file():
        command = [
            str(native_executable), str(model_path), str(tensor_path), str(labels_path),
            "--tensor", "--layout", "NTCHW", "--top-k", "5", "--repeat", "1",
        ]
        native = subprocess.run(command, check=False, capture_output=True, text=True)
        (output / "native-tensor-smoke.stdout.txt").write_text(native.stdout, encoding="utf-8")
        (output / "native-tensor-smoke.stderr.txt").write_text(native.stderr, encoding="utf-8")
        native_rows = []
        for line in native.stdout.splitlines():
            fields = line.split("\t")
            if len(fields) == 3:
                native_rows.append((int(fields[0]), fields[1], float(fields[2])))
        source_probs = np.exp(source_logits[0].astype(np.float64) - np.max(source_logits[0]))
        source_probs /= source_probs.sum()
        probability_errors = [abs(row[2] - source_probs[index]) for row, index in zip(native_rows, source_top[:5])]
        native_top5 = [row[0] for row in native_rows]
        native_probabilities_finite = all(np.isfinite(row[2]) for row in native_rows)
        native_labels_match = len(native_rows) == 5 and all(row[1] == labels[row[0]] for row in native_rows)
        native_ok = (
            native.returncode == 0 and len(native_rows) == 5
            and native_probabilities_finite and native_labels_match
            and native_top5 == source_top[:5].tolist()
            and max(probability_errors, default=float("inf")) <= 1e-6
        )
        run["native_tensor_fixture_smoke"] = "passed" if native_ok else "failed"
        run["native_tensor_fixture"] = {
            "executable": str(native_executable),
            "exit_code": native.returncode,
            "top5_indices": native_top5,
            "source_top5_indices": source_top[:5].tolist(),
            "probabilities_finite": native_probabilities_finite,
            "labels_match_manifest": native_labels_match,
            "max_probability_error": max(probability_errors, default=None),
            "probability_tolerance": 1e-6,
            "stdout_sha256": sha256(output / "native-tensor-smoke.stdout.txt"),
            "stderr_sha256": sha256(output / "native-tensor-smoke.stderr.txt"),
        }
        if not native_ok:
            run["status"] = "native_tensor_fixture_failed"
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run, indent=2))
    return 2 if gate_failures or run["native_tensor_fixture_smoke"] == "failed" else 0


def main() -> int:
    try:
        return _run()
    except BaseException as error:
        if ACTIVE_OUTPUT is not None:
            (ACTIVE_OUTPUT / "run.json").write_text(json.dumps({
                "status": "failed",
                "candidate_id": "videomae-base-finetuned-kinetics400",
                "error_type": type(error).__name__,
                "error": str(error),
                "scope": "deterministic tensor fixture only; no video inference",
            }, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
