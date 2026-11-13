#!/usr/bin/env python3
"""Compare VideoMAE source processor and native C++ preprocessing on one real clip.

This is a bounded parity/smoke check, not an accuracy evaluation. The test clip
is supplied by path and is never copied into the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MAX_TENSOR_ABS = 0.05
MEAN_TENSOR_ABS = 0.005
ACTIVE_OUTPUT: Path | None = None


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compile_probe(root: Path, output: Path) -> Path:
    probe = root / "scripts/videomae_video_probe.cpp"
    binary = output / "videomae_video_probe"
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True).split()
    command = ["c++", "-std=c++20", "-O2", "-Wno-deprecated-enum-enum-conversion", "-I", str(root / "include"), str(probe), str(root / "src/video.cpp"), *flags, "-o", str(binary)]
    subprocess.run(command, check=True)
    return binary


def load_model(snapshot: Path, torch: object, transformers: object):
    """Load the exact legacy checkpoint with the exporter’s explicit bias map."""
    import re
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForVideoClassification

    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForVideoClassification.from_config(config).cpu()
    state = load_file(str(snapshot / "model.safetensors"), device="cpu")
    renamed = zeroed = 0
    for key in list(state):
        match = re.fullmatch(r"videomae\.encoder\.layer\.(\d+)\.attention\.attention\.(q_bias|v_bias)", key)
        if match:
            layer, old = match.groups()
            new = "query" if old == "q_bias" else "value"
            state[f"videomae.encoder.layer.{layer}.attention.attention.{new}.bias"] = state.pop(key)
            renamed += 1
    for layer in range(config.num_hidden_layers):
        key = f"videomae.encoder.layer.{layer}.attention.attention.key.bias"
        value = f"videomae.encoder.layer.{layer}.attention.attention.value.bias"
        if key not in state:
            state[key] = torch.zeros_like(state[value])
            zeroed += 1
    if renamed != 2 * config.num_hidden_layers or zeroed != config.num_hidden_layers:
        raise RuntimeError(f"unexpected checkpoint bias layout ({renamed=}, {zeroed=})")
    loaded = model.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"checkpoint state mismatch: {loaded}")
    model.eval()
    return model


def run() -> int:
    global ACTIVE_OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--snapshot", type=Path, default=Path.home() / ".cache/huggingface/hub/models--MCG-NJU--videomae-base-finetuned-kinetics/snapshots/488eb9a0565f257b32866000305c8178965eb9f6")
    parser.add_argument("--output-dir", type=Path, default=Path("results/videomae-video-smoke"))
    parser.add_argument("--native-executable", type=Path, default=Path("build-release/inference_app"))
    args = parser.parse_args()
    video = args.video.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ACTIVE_OUTPUT = output
    (output / "run.json").write_text(json.dumps({"status": "running", "video_sha256": digest(video)}, indent=2) + "\n")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")

    import numpy as np
    import onnxruntime as ort
    import torch
    import transformers
    from PIL import Image
    from transformers import VideoMAEImageProcessor
    torch.set_num_threads(4)

    root = Path(__file__).resolve().parents[1]
    probe = compile_probe(root, output)
    probe_result = subprocess.run([str(probe), str(video), str(output)], capture_output=True, text=True)
    (output / "probe.stdout.txt").write_text(probe_result.stdout)
    (output / "probe.stderr.txt").write_text(probe_result.stderr)
    if probe_result.returncode:
        raise RuntimeError(f"C++ video probe failed ({probe_result.returncode}): {probe_result.stderr}")
    native_meta = json.loads((output / "native-video.json").read_text())
    frames = [Image.open(output / f"frame-{i}.png").convert("RGB") for i in range(16)]
    processor = VideoMAEImageProcessor.from_pretrained(str(args.snapshot), local_files_only=True)
    source_inputs = processor(images=frames, return_tensors="pt")["pixel_values"].contiguous()
    native_input = np.fromfile(output / "native-preprocessed.f32", dtype="<f4").reshape(1, 16, 3, 224, 224)
    source_input = source_inputs.numpy()
    tensor_error = np.abs(source_input - native_input)
    tensor_max = float(tensor_error.max())
    tensor_mean = float(tensor_error.mean())
    if source_inputs.shape != (1, 16, 3, 224, 224):
        raise RuntimeError(f"unexpected processor shape {tuple(source_inputs.shape)}")
    count = native_meta["decoded_frame_count"]
    expected_indices = [int(i * (count - 1) / 15 + 0.5) for i in range(16)]
    indices_match = native_meta["frame_indices"] == expected_indices

    snapshot = args.snapshot.resolve(strict=True)
    model_dir = root / "results/videomae-kinetics400"
    prior_run = json.loads((model_dir / "run.json").read_text())
    prior_manifest = json.loads((model_dir / "manifest.json").read_text())
    for key, artifact_name in (("onnx", "classifier.onnx"), ("labels", "labels.txt"), ("checkpoint", "model.safetensors")):
        if digest(model_dir / artifact_name) != prior_manifest["artifacts"][key]["sha256"]:
            raise RuntimeError(f"candidate {key} SHA-256 differs from its recorded manifest")
    if digest(snapshot / "model.safetensors") != prior_run["model_sha256"]:
        raise RuntimeError("checkpoint differs from prior candidate run")
    if digest(snapshot / "config.json") != prior_run["checkpoint_config_sha256"] or digest(snapshot / "preprocessor_config.json") != prior_run["checkpoint_processor_config_sha256"]:
        raise RuntimeError("checkpoint configs differ from prior candidate run")
    installed_module = Path(transformers.__file__).resolve().parent / "models/videomae/modeling_videomae.py"
    installed_module_sha = digest(installed_module)
    if installed_module_sha != prior_run["transformers_modeling_videomae_sha256"]:
        raise RuntimeError("installed VideoMAE source module differs from prior source-to-ONNX run")
    if installed_module_sha != "3dcecf60a7d34162540f5451664fe62945ad7ba5ea98d7d1fb0de3463475e025":
        raise RuntimeError("installed VideoMAE module differs from the official pinned source file")
    model = load_model(snapshot, torch, transformers)
    with torch.inference_mode():
        source_logits = model(pixel_values=source_inputs).logits.cpu().numpy()
    session = ort.InferenceSession(str((model_dir / "classifier.onnx").resolve()), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"video": source_input})[0]
    native_input_logits = session.run(["logits"], {"video": native_input})[0]
    np.save(output / "source-processor-logits.npy", source_logits)
    np.save(output / "onnx-source-processor-logits.npy", onnx_logits)
    np.save(output / "onnx-native-processor-logits.npy", native_input_logits)
    source_inputs.numpy().astype("<f4", copy=False).tofile(output / "source-preprocessed.f32")
    ort_error = np.abs(source_logits - onnx_logits)
    source_top5 = np.argsort(-source_logits[0], kind="stable")[:5].tolist()
    onnx_top5 = np.argsort(-onnx_logits[0], kind="stable")[:5].tolist()

    source_tensor = output / "source-preprocessed.f32"
    source_inputs.numpy().astype("<f4", copy=False).tofile(source_tensor)
    config = output / "preprocessing.json"
    config.write_text(json.dumps({
        "shortest_edge": 224, "interpolation": 1, "antialias": True, "rescale": 1.0 / 255.0, "offset": 0.0,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }, indent=2) + "\n")
    cli_video = subprocess.run([
        str(args.native_executable.resolve(strict=True)), str(model_dir / "classifier.onnx"),
        str(video), str(model_dir / "labels.txt"), "--family", "videomae",
        "--config", str(config), "--layout", "NTCHW", "--top-k", "5", "--repeat", "1",
    ], capture_output=True, text=True)
    (output / "native-video-cli.stdout.txt").write_text(cli_video.stdout)
    (output / "native-video-cli.stderr.txt").write_text(cli_video.stderr)
    if cli_video.returncode:
        raise RuntimeError(f"native video CLI failed ({cli_video.returncode}): {cli_video.stderr}")
    native_rows = [line.split("\t") for line in cli_video.stdout.splitlines() if len(line.split("\t")) == 3]
    native_top5 = [int(row[0]) for row in native_rows]
    native_cli_tensor = subprocess.run([
        str(args.native_executable.resolve()), str(model_dir / "classifier.onnx"),
        str(output / "native-preprocessed.f32"), str(model_dir / "labels.txt"),
        "--tensor", "--layout", "NTCHW", "--top-k", "5", "--repeat", "1",
    ], capture_output=True, text=True)
    (output / "native-tensor-cli.stdout.txt").write_text(native_cli_tensor.stdout)
    (output / "native-tensor-cli.stderr.txt").write_text(native_cli_tensor.stderr)
    if native_cli_tensor.returncode:
        raise RuntimeError(f"native tensor CLI failed ({native_cli_tensor.returncode}): {native_cli_tensor.stderr}")
    native_tensor_top5 = [int(line.split("\t", 1)[0]) for line in native_cli_tensor.stdout.splitlines() if "\t" in line]
    cross_logits_error = np.abs(source_logits - onnx_logits).flatten()  # Same source tensor; strict export gate.
    result = {
        "status": "completed",
        "video_path": str(video), "video_sha256": digest(video),
        "decoded_frame_count": count, "sampled_frame_indices": native_meta["frame_indices"],
        "independent_half_up_indices_match": indices_match,
        "independent_selected_frame_pixels_verified": native_meta.get("independent_sequential_frame_check") is True,
        "source_processor": "VideoMAEImageProcessor from cached checkpoint; selected C++ decoded frames exported losslessly as PNG",
        "tensor_shape": list(source_inputs.shape), "tensor_layout": "NTCHW", "color_order": "RGB",
        "processor_cpp_tensor_max_abs_error": tensor_max, "processor_cpp_tensor_mean_abs_error": tensor_mean,
        "processor_cpp_thresholds": {"max_abs_le": MAX_TENSOR_ABS, "mean_abs_le": MEAN_TENSOR_ABS},
        "processor_cpp_parity_passed": tensor_max <= MAX_TENSOR_ABS and tensor_mean <= MEAN_TENSOR_ABS and indices_match,
        "source_onnx_max_abs_error": float(cross_logits_error.max()),
        "source_onnx_mean_abs_error": float(cross_logits_error.mean()),
        "source_onnx_top5": source_top5, "onnx_top5": onnx_top5,
        "source_onnx_gate_passed": float(cross_logits_error.max()) <= 1e-4 and float(cross_logits_error.mean()) <= 1e-5 and source_top5 == onnx_top5,
        "native_video_cli_top5": native_top5, "native_tensor_cli_top5": native_tensor_top5,
        "source_vs_native_video_top5_match": source_top5 == native_top5,
        "source_vs_native_video_logits": "observational only because HF and C++ processor tensors are not identical; report top-5 agreement separately",
        "note": "Native CLI reports probabilities, not logits. Its exact native tensor input is independently run through ONNX Runtime for probability parity; source and native video top-5 are compared as a real-clip smoke.",
        "transformers_version": transformers.__version__,
        "transformers_modeling_videomae_sha256": installed_module_sha,
        "transformers_source_file_matches_verified_commit": installed_module_sha == "3dcecf60a7d34162540f5451664fe62945ad7ba5ea98d7d1fb0de3463475e025",
        "transformers_source_revision_full_distribution_verified": False,
        "probe_sha256": digest(probe), "native_video_json_sha256": digest(output / "native-video.json"),
        "native_executable_sha256": digest(args.native_executable.resolve()),
        "validation_script_sha256": digest(Path(__file__).resolve()),
        "source_frame_sha256": [digest(output / f"frame-{i}.png") for i in range(16)],
        "source_input_sha256": digest(output / "source-preprocessed.f32"),
        "native_input_sha256": digest(output / "native-preprocessed.f32"),
        "source_logits_sha256": digest(output / "source-processor-logits.npy"),
        "onnx_source_logits_sha256": digest(output / "onnx-source-processor-logits.npy"),
        "onnx_native_logits_sha256": digest(output / "onnx-native-processor-logits.npy"),
    }
    # The native CLI exposes probabilities, not raw logits. Compare against the
    # source softmax with the same frozen top-5 probability tolerance used by the
    # earlier tensor smoke, and retain parsed label/probability observations.
    native_probs = [(int(row[0]), row[1], float(row[2])) for row in native_rows]
    native_tensor_probs = [(int(line.split("\t")[0]), line.split("\t")[1], float(line.split("\t")[2]))
                           for line in native_cli_tensor.stdout.splitlines() if len(line.split("\t")) == 3]
    source_prob = np.exp(source_logits[0].astype(np.float64) - np.max(source_logits[0]))
    source_prob /= source_prob.sum()
    native_source_prob = np.exp(native_input_logits[0].astype(np.float64) - np.max(native_input_logits[0]))
    native_source_prob /= native_source_prob.sum()
    native_tensor_prob_errors = [abs(p - native_source_prob[index]) for index, _, p in native_tensor_probs]
    native_video_prob_errors = [abs(p - native_source_prob[index]) for index, _, p in native_probs]
    labels = (model_dir / "labels.txt").read_text().splitlines()
    labels_match = len(native_probs) == 5 and all(label == labels[index] for index, label, _ in native_probs)
    tensor_labels_match = len(native_tensor_probs) == 5 and all(label == labels[index] for index, label, _ in native_tensor_probs)
    native_input_top5 = np.argsort(-native_input_logits[0], kind="stable")[:5].tolist()
    native_video_probability_gate = (
        len(native_probs) == 5 and all(np.isfinite(p) for _, _, p in native_probs) and labels_match
        and native_top5 == native_input_top5
        and max(native_video_prob_errors, default=float("inf")) <= 1e-6
    )
    native_tensor_probability_gate = (
        len(native_tensor_probs) == 5 and all(np.isfinite(p) for _, _, p in native_tensor_probs) and tensor_labels_match
        and native_tensor_top5 == native_input_top5
        and max(native_tensor_prob_errors, default=float("inf")) <= 1e-6
    )
    result.update({
        "native_video_probabilities_finite": all(np.isfinite(p) for _, _, p in native_probs),
        "native_video_labels_match": labels_match,
        "native_video_vs_onnx_probability_max_abs_error": max(native_video_prob_errors, default=None),
        "native_video_vs_onnx_probability_tolerance": 1e-6,
        "native_video_vs_onnx_probability_gate_passed": native_video_probability_gate,
        "native_tensor_vs_onnx_probability_max_abs_error": max(native_tensor_prob_errors, default=None),
        "native_tensor_vs_onnx_probability_tolerance": 1e-6,
        "native_tensor_vs_onnx_probability_gate_passed": native_tensor_probability_gate,
        "source_native_video_top5_match": source_top5 == native_top5,
        "source_native_video_top5_probability_delta": [
            {"class_index": index, "source_probability": float(source_prob[index]), "native_video_probability": p,
             "absolute_delta": abs(p - source_prob[index])}
            for index, _, p in native_probs
        ],
        "native_tensor_cli_top5_matches_native_video": native_tensor_top5 == native_top5,
    })
    serialized = json.dumps(result, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
    (output / "run.json").write_text(serialized + "\n")
    print(serialized)
    gates = ["independent_half_up_indices_match", "independent_selected_frame_pixels_verified", "processor_cpp_parity_passed", "source_onnx_gate_passed", "source_native_video_top5_match", "native_video_vs_onnx_probability_gate_passed", "native_tensor_vs_onnx_probability_gate_passed", "native_tensor_cli_top5_matches_native_video"]
    return 0 if all(result[name] for name in gates) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception as error:
        if ACTIVE_OUTPUT is not None:
            (ACTIVE_OUTPUT / "run.json").write_text(json.dumps({
                "status": "failed", "error_type": type(error).__name__, "error": str(error)
            }, indent=2) + "\n")
        print(f"video validation failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise
