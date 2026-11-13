#!/usr/bin/env python3
"""Local, fail-closed checks for experiment manifests and official HMDB-51 splits.

This tool audits declarations and supplied split/decode inventories only. It does
not download assets, inspect ONNX graphs, run inference, or establish admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any


REVISION_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SPLIT_SUFFIX_RE = re.compile(r"_test_split([123])\.txt$")
LAYOUTS = {"NTCHW", "NCTHW", "NTHWC"}
ADMISSION_BLOCKERS = [
    "actual ONNX graph inspection pending",
    "source-to-C++ tensor and logit parity pending",
    "real-model smoke pending",
]


class ValidationError(Exception):
    """Input failed a local contract check."""


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _require_object(value: Any, where: str, required: set[str], optional: set[str] = frozenset()) -> list[str]:
    if not isinstance(value, dict):
        return [f"{where} must be an object"]
    errors = [f"{where} is missing required field {key!r}" for key in sorted(required - value.keys())]
    errors.extend(f"{where} has unknown field {key!r}" for key in sorted(value.keys() - required - optional))
    return errors


def _nonempty_string(value: Any, where: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{where} must be a nonempty string")


def _known_string(value: Any, where: str, errors: list[str]) -> None:
    _nonempty_string(value, where, errors)
    _known_metadata(value, where, errors)


def _known_metadata(value: Any, where: str, errors: list[str]) -> None:
    if value is None or (isinstance(value, str) and value.strip().lower() in {"unknown", "unspecified", "n/a"}):
        errors.append(f"{where} must be explicit metadata, not null/unknown")
    elif isinstance(value, dict):
        for key, child in value.items():
            _known_metadata(child, f"{where}.{key}", errors)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _known_metadata(child, f"{where}[{index}]", errors)


def _revision(value: Any, where: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not REVISION_RE.fullmatch(value):
        errors.append(f"{where} must be a full immutable hexadecimal revision (40 or 64 digits)")


def _shape(value: Any, where: str, errors: list[str]) -> list[int] | None:
    if not isinstance(value, list) or not all(type(item) is int and item > 0 for item in value):
        errors.append(f"{where} must be a list of positive fixed dimensions")
        return None
    return value


def validate_manifest_metadata(manifest: Any) -> list[str]:
    errors = _require_object(
        manifest,
        "manifest",
        {
            "schema_version", "candidate_id", "evaluation_mode", "checkpoint",
            "source_code", "processor", "temporal", "pooling", "head", "classes",
            "artifacts", "graph", "pretraining",
        },
    )
    if not isinstance(manifest, dict):
        return errors
    required_top_level = {
        "schema_version", "candidate_id", "evaluation_mode", "checkpoint",
        "source_code", "processor", "temporal", "pooling", "head", "classes",
        "artifacts", "graph", "pretraining",
    }
    if required_top_level - manifest.keys():
        return errors

    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        errors.append("manifest.schema_version must equal 1")
    _nonempty_string(manifest["candidate_id"], "manifest.candidate_id", errors)
    if not isinstance(manifest["evaluation_mode"], str) or manifest["evaluation_mode"] not in {"pretrained_classifier", "supervised_probe"}:
        errors.append("manifest.evaluation_mode must be pretrained_classifier or supervised_probe")

    for key in ("checkpoint", "source_code"):
        section = manifest[key]
        required = {"id", "revision"} if key == "checkpoint" else {"repository", "revision"}
        errors.extend(_require_object(section, f"manifest.{key}", required))
        if isinstance(section, dict):
            name_key = "id" if key == "checkpoint" else "repository"
            _known_string(section.get(name_key), f"manifest.{key}.{name_key}", errors)
            _revision(section.get("revision"), f"manifest.{key}.revision", errors)

    processor = manifest["processor"]
    errors.extend(_require_object(processor, "manifest.processor", {"name", "source", "revision", "color_space", "settings"}))
    if isinstance(processor, dict):
        for key in ("name", "source"):
            _known_string(processor.get(key), f"manifest.processor.{key}", errors)
        _revision(processor.get("revision"), "manifest.processor.revision", errors)
        if processor.get("color_space") != "RGB":
            errors.append("manifest.processor.color_space must be RGB")
        if not isinstance(processor.get("settings"), dict) or not processor.get("settings"):
            errors.append("manifest.processor.settings must be a nonempty object")
        else:
            _known_metadata(processor["settings"], "manifest.processor.settings", errors)

    temporal = manifest["temporal"]
    errors.extend(_require_object(temporal, "manifest.temporal", {"frame_count", "sampling", "rounding"}))
    if isinstance(temporal, dict):
        if type(temporal.get("frame_count")) is not int or temporal.get("frame_count", 0) <= 0:
            errors.append("manifest.temporal.frame_count must be a positive integer")
        for key in ("sampling", "rounding"):
            _nonempty_string(temporal.get(key), f"manifest.temporal.{key}", errors)
            _known_metadata(temporal.get(key), f"manifest.temporal.{key}", errors)

    pooling = manifest["pooling"]
    errors.extend(_require_object(pooling, "manifest.pooling", {"method"}))
    if isinstance(pooling, dict):
        _known_string(pooling.get("method"), "manifest.pooling.method", errors)

    head = manifest["head"]
    errors.extend(_require_object(head, "manifest.head", {"status", "type", "provenance", "embedded"}))
    if isinstance(head, dict):
        if not isinstance(head.get("status"), str) or head.get("status") not in {"pretrained", "trained"}:
            errors.append("manifest.head.status must be pretrained or trained")
        for key in ("type", "provenance"):
            _known_string(head.get(key), f"manifest.head.{key}", errors)
        if head.get("embedded") is not True:
            errors.append("manifest.head.embedded must be true")
        if isinstance(manifest.get("evaluation_mode"), str):
            expected_status = {
                "pretrained_classifier": "pretrained",
                "supervised_probe": "trained",
            }.get(manifest["evaluation_mode"])
            if expected_status and head.get("status") != expected_status:
                errors.append("manifest.head.status must agree with evaluation_mode")

    classes = manifest["classes"]
    if not isinstance(classes, list) or not classes:
        errors.append("manifest.classes must be a nonempty ordered list")
        classes = []
    if any(not isinstance(name, str) or not name.strip() for name in classes):
        errors.append("manifest.classes entries must be nonempty strings")
    elif len(set(classes)) != len(classes):
        errors.append("manifest.classes contains duplicate labels")
    else:
        for index, name in enumerate(classes):
            _known_string(name, f"manifest.classes[{index}]", errors)

    artifacts = manifest["artifacts"]
    errors.extend(_require_object(artifacts, "manifest.artifacts", {"onnx", "labels", "checkpoint"}))
    if isinstance(artifacts, dict):
        for key, artifact in artifacts.items():
            location = f"manifest.artifacts.{key}"
            errors.extend(_require_object(artifact, location, {"path", "sha256"}))
            if isinstance(artifact, dict):
                artifact_path = artifact.get("path")
                _known_string(artifact_path, f"{location}.path", errors)
                if not _safe_artifact_path(artifact_path):
                    errors.append(f"{location}.path must be a safe relative path without traversal")
                checksum = artifact.get("sha256")
                if not isinstance(checksum, str) or not SHA256_RE.fullmatch(checksum):
                    errors.append(f"{location}.sha256 must be a lowercase SHA-256 hex digest")

    graph = manifest["graph"]
    errors.extend(_require_object(graph, "manifest.graph", {"layout", "input", "output"}))
    frame_count = temporal.get("frame_count") if isinstance(temporal, dict) else None
    if isinstance(graph, dict):
        layout = graph.get("layout")
        if not isinstance(layout, str) or layout not in LAYOUTS:
            errors.append("manifest.graph.layout must be NTCHW, NCTHW, or NTHWC")
        input_graph = graph.get("input")
        errors.extend(_require_object(input_graph, "manifest.graph.input", {"name", "dtype", "shape"}))
        if isinstance(input_graph, dict):
            _nonempty_string(input_graph.get("name"), "manifest.graph.input.name", errors)
            if input_graph.get("dtype") != "float32":
                errors.append("manifest.graph.input.dtype must be float32")
            dims = _shape(input_graph.get("shape"), "manifest.graph.input.shape", errors)
            if dims is not None:
                if len(dims) != 5 or dims[0] != 1:
                    errors.append("manifest.graph.input.shape must be fixed rank 5 with batch size one")
                elif isinstance(layout, str) and layout in LAYOUTS:
                    temporal_axis, channel_axis = {
                        "NTCHW": (1, 2), "NCTHW": (2, 1), "NTHWC": (1, 4)
                    }[layout]
                    if dims[channel_axis] != 3:
                        errors.append("manifest.graph.input.shape must have three RGB channels")
                    if type(frame_count) is int and dims[temporal_axis] != frame_count:
                        errors.append("manifest.graph.input temporal dimension must match temporal.frame_count")
        output_graph = graph.get("output")
        errors.extend(_require_object(output_graph, "manifest.graph.output", {"name", "dtype", "shape", "semantics"}))
        if isinstance(output_graph, dict):
            _nonempty_string(output_graph.get("name"), "manifest.graph.output.name", errors)
            if output_graph.get("dtype") != "float32":
                errors.append("manifest.graph.output.dtype must be float32")
            if output_graph.get("semantics") != "logits":
                errors.append("manifest.graph.output.semantics must be logits")
            dims = _shape(output_graph.get("shape"), "manifest.graph.output.shape", errors)
            if dims is not None and (len(dims) != 2 or dims[0] != 1 or dims[1] != len(classes)):
                errors.append("manifest.graph.output.shape must be [1, number_of_classes]")

    pretraining = manifest["pretraining"]
    errors.extend(_require_object(pretraining, "manifest.pretraining", {"source", "dataset", "overlap", "notes"}))
    if isinstance(pretraining, dict):
        _nonempty_string(pretraining.get("source"), "manifest.pretraining.source", errors)
        _nonempty_string(pretraining.get("dataset"), "manifest.pretraining.dataset", errors)
        if not isinstance(pretraining.get("overlap"), str) or pretraining.get("overlap") not in {"known", "unknown"}:
            errors.append("manifest.pretraining.overlap must be known or unknown")
        _nonempty_string(pretraining.get("notes"), "manifest.pretraining.notes", errors)
    return errors


def _safe_relative_file(base: Path, relative: str) -> Path:
    if not _safe_artifact_path(relative):
        raise ValidationError(f"unsafe artifact path: {relative!r}")
    path = Path(relative)
    resolved_base = base.resolve()
    resolved = (base / path).resolve()
    if resolved != resolved_base and resolved_base not in resolved.parents:
        raise ValidationError(f"artifact path escapes manifest directory: {relative!r}")
    if not resolved.is_file():
        raise ValidationError(f"artifact file does not exist: {relative!r}")
    return resolved


def _safe_artifact_path(relative: Any) -> bool:
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        return False
    posix = PurePosixPath(relative)
    return not posix.is_absolute() and all(part not in {"", ".", ".."} for part in posix.parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(path: Path, verify_files: bool = False) -> dict[str, Any]:
    try:
        manifest = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, ValueError) as error:
        return {
            "schema_version": 1, "candidate_id": None, "metadata_valid": False,
            "files_verified": False, "admitted": False,
            "errors": [f"cannot read manifest: {error}"], "blockers": ADMISSION_BLOCKERS,
        }
    errors = validate_manifest_metadata(manifest)
    metadata_valid = not errors
    file_results: dict[str, Any] = {}
    files_verified = False
    if verify_files and metadata_valid:
        files_verified = True
        for name, artifact in manifest["artifacts"].items():
            try:
                artifact_path = _safe_relative_file(path.parent, artifact["path"])
                actual = _sha256(artifact_path)
                matched = actual == artifact["sha256"]
                file_results[name] = {"path": artifact["path"], "sha256": actual, "matches": matched}
                if not matched:
                    files_verified = False
                    errors.append(f"manifest.artifacts.{name} SHA-256 does not match file")
                if name == "labels" and matched:
                    labels = artifact_path.read_text(encoding="utf-8").splitlines()
                    if labels != manifest["classes"]:
                        files_verified = False
                        errors.append("labels file order/content does not match manifest.classes")
            except (OSError, UnicodeError, ValidationError) as error:
                files_verified = False
                errors.append(f"manifest.artifacts.{name}: {error}")
    report = {
        "schema_version": 1,
        "candidate_id": manifest.get("candidate_id") if isinstance(manifest, dict) else None,
        "metadata_valid": metadata_valid,
        "files_verified": files_verified,
        "admitted": False,
        "blockers": ADMISSION_BLOCKERS,
        "errors": errors,
    }
    if file_results:
        report["artifact_checks"] = file_results
    return report


def _parse_clip_path(value: str, expected_class: str) -> str:
    if "\x00" in value:
        raise ValidationError("clip path must not contain NUL bytes")
    if "\\" in value:
        raise ValidationError("clip path must use POSIX separators")
    path = PurePosixPath(value)
    if path.is_absolute() or len(path.parts) < 2 or any(part in {".", ".."} for part in path.parts):
        raise ValidationError("clip path must be a safe relative class/filename path")
    if path.parts[0] != expected_class:
        raise ValidationError(f"clip path prefix {path.parts[0]!r} does not match class {expected_class!r}")
    if path.suffix.lower() != ".avi":
        raise ValidationError("official HMDB clip path must end in .avi")
    return path.as_posix()


def _load_class_order(path: Path, expected_classes: int, synthetic_subset: bool) -> list[str]:
    classes = path.read_text(encoding="utf-8").splitlines()
    if len(classes) != expected_classes:
        raise ValidationError(f"class order has {len(classes)} entries; expected {expected_classes}")
    if any(not value.strip() for value in classes) or len(set(classes)) != len(classes):
        raise ValidationError("class order must contain unique nonempty class names")
    if any("\x00" in value or value in {".", ".."} or "/" in value or "\\" in value for value in classes):
        raise ValidationError("class names must be safe single path components")
    if expected_classes != 51 and not synthetic_subset:
        raise ValidationError("non-51 class inventories require the explicit --synthetic-subset flag")
    if synthetic_subset and not 1 <= expected_classes < 51:
        raise ValidationError("--synthetic-subset requires an expected class count from 1 through 50")
    return classes


def _parse_split_file(path: Path, class_name: str) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            raw_path, raw_tag = raw.rsplit(None, 1)
        except ValueError as error:
            raise ValidationError(f"{path.name}:{line_number}: expected '<relative clip path> <tag>'") from error
        # Official rows are ``bare_filename.avi tag``; class comes from the
        # split filename, not the row path.
        if "/" in raw_path or "\\" in raw_path:
            raise ValidationError(f"{path.name}:{line_number}: expected a bare clip filename")
        clip_id = _parse_clip_path(f"{class_name}/{raw_path}", class_name)
        if clip_id in seen:
            raise ValidationError(f"{path.name}:{line_number}: duplicate clip ID {clip_id!r}")
        seen.add(clip_id)
        if raw_tag not in {"0", "1", "2"}:
            raise ValidationError(f"{path.name}:{line_number}: tag must be exact token 0, 1, or 2")
        tag = int(raw_tag)
        rows.append((clip_id, tag))
    return rows


def _decode_reports(paths: list[Path], evaluation_ids: set[str]) -> tuple[dict[str, Any], list[str]]:
    if not paths:
        return {"status": "not_supplied", "candidate_count": 0, "common_eligible": None, "candidates": []}, []
    errors: list[str] = []
    candidates = []
    seen_candidate_ids: set[str] = set()
    for path in paths:
        try:
            data = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(f"cannot read decode report {path}: {error}")
            continue
        errors.extend(_require_object(data, f"decode report {path.name}", {"candidate_id", "decoded", "failures"}))
        if not isinstance(data, dict):
            continue
        candidate_id = data.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            errors.append(f"decode report {path.name} has invalid candidate_id")
            continue
        if candidate_id in seen_candidate_ids:
            errors.append(f"duplicate decode report candidate_id {candidate_id!r}")
        seen_candidate_ids.add(candidate_id)
        decoded = data.get("decoded")
        failures = data.get("failures")
        if not isinstance(decoded, list) or not isinstance(failures, list):
            errors.append(f"decode report {path.name} decoded/failures must be lists")
            continue
        decoded_set: set[str] = set()
        failed_set: set[str] = set()
        normalized_failures = []
        for clip_id in decoded:
            if not isinstance(clip_id, str) or clip_id not in evaluation_ids:
                errors.append(f"decode report {path.name} has unknown decoded clip {clip_id!r}")
                continue
            if clip_id in decoded_set:
                errors.append(f"decode report {path.name} duplicates decoded clip {clip_id!r}")
            decoded_set.add(clip_id)
        for entry in failures:
            errors.extend(_require_object(entry, f"decode report {path.name} failure", {"clip_id", "reason"}))
            if not isinstance(entry, dict):
                continue
            clip_id, reason = entry.get("clip_id"), entry.get("reason")
            if not isinstance(clip_id, str) or clip_id not in evaluation_ids:
                errors.append(f"decode report {path.name} has unknown failed clip {clip_id!r}")
                continue
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"decode report {path.name} failure for {clip_id!r} has no reason")
            if clip_id in failed_set:
                errors.append(f"decode report {path.name} duplicates failed clip {clip_id!r}")
            failed_set.add(clip_id)
            normalized_failures.append({"clip_id": clip_id, "reason": reason})
        if decoded_set & failed_set:
            errors.append(f"decode report {path.name} marks clips both decoded and failed")
        if decoded_set | failed_set != evaluation_ids:
            errors.append(f"decode report {path.name} must classify every train/test clip exactly once")
        candidates.append({
            "candidate_id": candidate_id,
            "decoded": sorted(decoded_set),
            "failures": sorted(normalized_failures, key=lambda item: item["clip_id"]),
        })
    common = set.intersection(*(set(item["decoded"]) for item in candidates)) if candidates else set()
    report = {
        "status": "reports_validated" if candidates and not errors else "invalid",
        "candidate_count": len(candidates),
        "common_eligible": sorted(common) if candidates else None,
        "common_eligible_count": len(common) if candidates else None,
        "candidates": candidates,
    }
    return report, errors


def audit_hmdb_splits(
    split_dir: Path,
    class_order_path: Path,
    decode_report_paths: list[Path] | None = None,
    expected_classes: int = 51,
    synthetic_subset: bool = False,
) -> dict[str, Any]:
    try:
        classes = _load_class_order(class_order_path, expected_classes, synthetic_subset)
    except (OSError, UnicodeError, ValidationError) as error:
        return {"status": "invalid", "official_authenticity_verified": False, "decoding_performed_by_tool": False, "errors": [str(error)]}
    errors: list[str] = []
    expected_files = {f"{class_name}_test_split{split}.txt" for class_name in classes for split in (1, 2, 3)}
    existing_files = {path.name for path in split_dir.iterdir() if path.is_file() and SPLIT_SUFFIX_RE.search(path.name)}
    missing = sorted(expected_files - existing_files)
    unexpected = sorted(existing_files - expected_files)
    if missing:
        errors.append(f"missing official split files: {missing}")
    if unexpected:
        errors.append(f"split files not present in class order: {unexpected}")
    split_summaries: dict[str, Any] = {}
    split_ids: dict[int, set[str]] = {}
    evaluation_ids_by_split: dict[int, set[str]] = {}
    train_ids_by_split: dict[int, set[str]] = {}
    test_ids_by_split: dict[int, set[str]] = {}
    train_test_overlap: dict[int, list[str]] = {}
    for split in (1, 2, 3):
        universe: set[str] = set()
        train: set[str] = set()
        test: set[str] = set()
        train_classes: set[str] = set()
        test_classes: set[str] = set()
        for class_name in classes:
            path = split_dir / f"{class_name}_test_split{split}.txt"
            if not path.is_file():
                continue
            try:
                rows = _parse_split_file(path, class_name)
            except (OSError, UnicodeError, ValidationError) as error:
                errors.append(str(error))
                continue
            for clip_id, tag in rows:
                universe.add(clip_id)
                if tag == 1:
                    train.add(clip_id)
                    train_classes.add(class_name)
                elif tag == 2:
                    test.add(clip_id)
                    test_classes.add(class_name)
        overlap = sorted(train & test)
        if overlap:
            errors.append(f"split {split} has train/test leakage: {overlap[:10]}")
        if train_classes != set(classes):
            errors.append(f"split {split} lacks a train clip for classes: {sorted(set(classes) - train_classes)}")
        if test_classes != set(classes):
            errors.append(f"split {split} lacks a test clip for classes: {sorted(set(classes) - test_classes)}")
        split_ids[split] = universe
        evaluation_ids_by_split[split] = train | test
        train_ids_by_split[split] = train
        test_ids_by_split[split] = test
        train_test_overlap[split] = overlap
        split_summaries[str(split)] = {
            "clip_universe_count": len(universe),
            "train_count": len(train),
            "test_count": len(test),
            "unused_count": len(universe - train - test),
            "classes_with_train": len(train_classes),
            "classes_with_test": len(test_classes),
            "train_ids": sorted(train),
            "test_ids": sorted(test),
            "train_test_overlap": overlap,
        }
    if split_ids and not (split_ids[1] == split_ids[2] == split_ids[3]):
        errors.append("official splits do not contain the same clip universe")
    evaluation_universe = set.union(*evaluation_ids_by_split.values()) if evaluation_ids_by_split else set()
    decode_summary, decode_errors = _decode_reports(decode_report_paths or [], evaluation_universe)
    errors.extend(decode_errors)
    common_eligible = set(decode_summary.get("common_eligible") or [])
    for split in (1, 2, 3):
        summary = split_summaries[str(split)]
        common_train = sorted(train_ids_by_split[split] & common_eligible)
        common_test = sorted(test_ids_by_split[split] & common_eligible)
        summary["common_eligible_train_count"] = len(common_train)
        summary["common_eligible_test_count"] = len(common_test)
        summary["common_eligible_train"] = common_train
        summary["common_eligible_test"] = common_test
    synthetic = expected_classes != 51 or synthetic_subset
    if errors:
        status = "invalid"
    elif synthetic:
        status = "synthetic_subset"
    elif decode_summary["status"] == "reports_validated":
        status = "decode_reports_validated"
    else:
        status = "inventory_only"
    return {
        "schema_version": 1,
        "status": status,
        "official_authenticity_verified": False,
        "decoding_performed_by_tool": False,
        "scope": "synthetic_subset" if synthetic else "official_51_class_inventory",
        "class_count": len(classes),
        "classes": classes,
        "class_order_sha256": hashlib.sha256(("\n".join(classes) + "\n").encode()).hexdigest(),
        "clip_universe_count": len(split_ids[1]),
        "train_test_clip_universe_count": len(evaluation_universe),
        "splits": split_summaries,
        "decode_reports": decode_summary,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest_parser = subparsers.add_parser("manifest", help="validate a version-1 candidate manifest")
    manifest_parser.add_argument("manifest", type=Path)
    manifest_parser.add_argument("--verify-files", action="store_true", help="stream-check artifact SHA-256 and label order")
    splits_parser = subparsers.add_parser("hmdb-splits", help="audit official HMDB-51 split text files and optional decode reports")
    splits_parser.add_argument("split_dir", type=Path)
    splits_parser.add_argument("--class-order", type=Path, required=True, help="one official class name per line")
    splits_parser.add_argument("--decode-report", type=Path, action="append", default=[], help="candidate decode report JSON; repeat per candidate")
    splits_parser.add_argument("--expected-classes", type=int, default=51)
    splits_parser.add_argument("--synthetic-subset", action="store_true", help="mark a non-51-class fixture as synthetic, never a real HMDB audit")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        report = validate_manifest(args.manifest, verify_files=args.verify_files)
        print(json.dumps(report, indent=2))
        return 0 if report["metadata_valid"] and not report["errors"] else 2
    if args.expected_classes != 51 and not args.synthetic_subset:
        parser.error("--expected-classes other than 51 requires --synthetic-subset")
    try:
        report = audit_hmdb_splits(
            args.split_dir, args.class_order, args.decode_report,
            expected_classes=args.expected_classes, synthetic_subset=args.synthetic_subset,
        )
    except OSError as error:
        report = {"status": "invalid", "official_authenticity_verified": False, "decoding_performed_by_tool": False, "errors": [str(error)]}
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in {"inventory_only", "decode_reports_validated", "synthetic_subset"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
