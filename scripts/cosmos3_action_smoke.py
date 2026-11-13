#!/usr/bin/env python3
"""Run a pinned Roboflow Cosmos 3 Edge zero-shot action-recognition smoke test.

This invokes the same inference-models action adapter used by Roboflow, with
NVIDIA's public base checkpoint. It is a runtime smoke test, not an accuracy
evaluation. Model weights are fetched from Hugging Face and are not stored in
this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from inference_models import __version__ as inference_models_version
from inference_models.models.cosmos3.cosmos3_action_recognition import (
    Cosmos3EdgeActionRecognition,
)


RF_COMMIT = "fad10bfc064569b9fef7b5ef7a5c6db8cddf5f9d"
HF_MODEL_ID = "nvidia/Cosmos3-Edge"
DEFAULT_HF_REVISION = "5b590285c565623fb8a47c123708d27866b0564a"
DEFAULT_VIDEO = "assets/example_action_id_av_0_input.mp4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sampled_rgb_frames(path: Path, duration_s: float, sample_fps: float):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode video: {path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not source_fps or source_fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError("Video has invalid FPS or frame count")
    if source_fps < sample_fps:
        cap.release()
        raise RuntimeError(
            f"Source video is {source_fps:g} FPS; at least {sample_fps:g} FPS is required"
        )
    duration = min(duration_s, frame_count / source_fps, 19.0)
    # Sample at the adapter's base default rate, while staying below its
    # 76-frame zero-shot whole-video call cap.
    timestamps = np.arange(0.0, duration, 1.0 / sample_fps)
    frames, source_indices = [], []
    last_index = -1
    for timestamp in timestamps:
        index = min(frame_count - 1, int(round(timestamp * source_fps)))
        if index == last_index:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Failed to decode expected source frame {index}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        source_indices.append(index)
        last_index = index
    cap.release()
    if not frames:
        raise RuntimeError("No frames decoded from video")
    return frames, source_indices, source_fps, frame_count


def installed_vcs_commit() -> str | None:
    distribution = importlib.metadata.distribution("inference-models")
    metadata = distribution.read_text("direct_url.json")
    if not metadata:
        return None
    return json.loads(metadata).get("vcs_info", {}).get("commit_id")


def nvidia_smi():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        return f"unavailable: {error}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, help="Use a local video instead of the pinned HF example")
    parser.add_argument("--output", type=Path, default=Path("cosmos3-smoke-result.json"))
    parser.add_argument("--revision", default=DEFAULT_HF_REVISION)
    parser.add_argument("--duration-seconds", type=float, default=10.0)
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this smoke test")
    if args.sample_fps != 4.0:
        raise RuntimeError("This test records the documented 4 FPS base sampling contract")
    if args.duration_seconds <= 0 or args.duration_seconds > 19.0:
        raise RuntimeError("Duration must be >0 and <=19s (76-frame base-call cap at 4 FPS)")

    api = HfApi()
    model_info = api.model_info(HF_MODEL_ID, revision=args.revision)
    resolved_revision = model_info.sha
    if resolved_revision != args.revision:
        raise RuntimeError(f"Hugging Face revision resolved unexpectedly: {resolved_revision}")
    snapshot = Path(
        snapshot_download(
            repo_id=HF_MODEL_ID,
            revision=args.revision,
            allow_patterns=[
                "assets/example_action_id_av_0_input.mp4",
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "chat_template.jinja",
                "processor_config.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "text_tokenizer/**",
                "vision_encoder/**",
                "transformer/diffusion_pytorch_model-0000*.safetensors",
            ],
        )
    )
    model_files = [
        {
            "path": str(artifact.relative_to(snapshot)),
            "size_bytes": artifact.stat().st_size,
            "sha256": sha256(artifact),
        }
        for artifact in sorted(path for path in snapshot.rglob("*") if path.is_file())
    ]
    video = args.video or snapshot / DEFAULT_VIDEO
    video = video.resolve()
    frames, source_indices, source_fps, source_count = read_sampled_rgb_frames(
        video, args.duration_seconds, args.sample_fps
    )

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    model = Cosmos3EdgeActionRecognition.from_pretrained(
        str(snapshot), device=device, local_files_only=True
    )
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_started
    installed_rf_commit = installed_vcs_commit()
    if installed_rf_commit != RF_COMMIT:
        raise RuntimeError(
            "inference-models must be installed from the pinned Roboflow commit "
            f"{RF_COMMIT}; installed VCS revision is {installed_rf_commit!r}"
        )

    # Keep the adapter's own generation call but retain the raw model response
    # alongside the parsed spans, including cases where parsing yields none.
    raw_response: list[object] = []
    original_prompt_video = model._reasoner.prompt_video

    def record_raw(*positional, **keywords):
        # Preserve the adapter's generation kwargs and capture its exact response.
        response = original_prompt_video(*positional, **keywords)
        raw_response.append(response)
        return response

    model._reasoner.prompt_video = record_raw
    torch.cuda.reset_peak_memory_stats(device)
    inference_started = time.perf_counter()
    predictions = model.infer(
        frames=frames,
        fps=args.sample_fps,
        class_names=None,
        max_new_tokens=args.max_new_tokens,
    )
    torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    if raw_response and isinstance(raw_response[0], dict):
        raw_answer = raw_response[0].get("answer", "")
        raw_thinking = raw_response[0].get("thinking", "")
    else:
        raw_answer = raw_response[0] if raw_response else None
        raw_thinking = None
    span_indices_valid = all(
        0 <= item.start_frame_idx <= item.end_frame_idx < len(source_indices)
        for item in predictions
    )
    if not span_indices_valid:
        raise RuntimeError("Model adapter returned a span outside sampled-frame coordinates")
    spans = [
        {
            "start_frame_idx_sampled": int(item.start_frame_idx),
            "end_frame_idx_sampled": int(item.end_frame_idx),
            "class_name": str(item.class_name),
            "source_frame_idx_start": source_indices[item.start_frame_idx],
            "source_frame_idx_end": source_indices[item.end_frame_idx],
            "confidence": getattr(item, "confidence", None),
        }
        for item in predictions
    ]
    if isinstance(raw_answer, (str, int, float, bool)) or raw_answer is None:
        serialized_answer = raw_answer
    else:
        serialized_answer = repr(raw_answer)
    if isinstance(raw_thinking, (str, int, float, bool)) or raw_thinking is None:
        serialized_thinking = raw_thinking
    else:
        serialized_thinking = repr(raw_thinking)
    result = {
        "status": "success" if spans else "partial_empty_spans",
        "task": "Roboflow Cosmos 3 Edge zero-shot action recognition",
        "roboflow_inference_commit": RF_COMMIT,
        "installed_roboflow_inference_commit": installed_rf_commit,
        "inference_models_version": inference_models_version,
        "model_id": HF_MODEL_ID,
        "model_revision": resolved_revision,
        "model_files": model_files,
        "model_license": "OpenMDW 1.1 License",
        "device": str(device),
        "torch_dtype": str(next(model._reasoner._model.parameters()).dtype),
        "video_path": str(video),
        "video_sha256": sha256(video),
        "video_source_fps": source_fps,
        "video_source_frame_count": source_count,
        "sample_fps": args.sample_fps,
        "sampled_frame_count": len(frames),
        "sampled_source_indices": source_indices,
        "sampled_resolution": [int(frames[0].shape[1]), int(frames[0].shape[0])],
        "duration_seconds_requested": args.duration_seconds,
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "raw_response": {"thinking": serialized_thinking, "answer": serialized_answer},
        "spans": spans,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "opencv": cv2.__version__,
            "nvidia_smi": nvidia_smi(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    # An empty parsed timeline is reported as a partial smoke, never promoted
    # to success based only on model loading or a generation call.
    return 0 if spans else 2


if __name__ == "__main__":
    raise SystemExit(main())
