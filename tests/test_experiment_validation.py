import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_experiment import audit_hmdb_splits, main, validate_manifest  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_manifest(root: Path) -> dict:
    (root / "classifier.onnx").write_bytes(b"synthetic onnx fixture")
    (root / "checkpoint.bin").write_bytes(b"synthetic checkpoint fixture")
    (root / "labels.txt").write_text("brush_hair\ncartwheel\n", encoding="utf-8")
    return {
        "schema_version": 1,
        "candidate_id": "synthetic-fixture",
        "evaluation_mode": "supervised_probe",
        "checkpoint": {"id": "org/model", "revision": "a" * 40},
        "source_code": {"repository": "https://example.invalid/code", "revision": "b" * 40},
        "processor": {
            "name": "fixture-processor", "source": "fixture", "revision": "c" * 40,
            "color_space": "RGB", "settings": {"resize": [8, 8]},
        },
        "temporal": {"frame_count": 2, "sampling": "uniform", "rounding": "half_up"},
        "pooling": {"method": "mean"},
        "head": {"status": "trained", "type": "linear", "provenance": "synthetic fixture", "embedded": True},
        "classes": ["brush_hair", "cartwheel"],
        "artifacts": {
            "onnx": {"path": "classifier.onnx", "sha256": digest(root / "classifier.onnx")},
            "labels": {"path": "labels.txt", "sha256": digest(root / "labels.txt")},
            "checkpoint": {"path": "checkpoint.bin", "sha256": digest(root / "checkpoint.bin")},
        },
        "graph": {
            "layout": "NTCHW",
            "input": {"name": "video", "dtype": "float32", "shape": [1, 2, 3, 8, 8]},
            "output": {"name": "logits", "dtype": "float32", "shape": [1, 2], "semantics": "logits"},
        },
        "pretraining": {"source": "synthetic fixture", "dataset": "unknown", "overlap": "unknown", "notes": "synthetic metadata only"},
    }


class ManifestValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = valid_manifest(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_metadata_and_files_pass_but_candidate_stays_unadmitted(self):
        self.save()
        report = validate_manifest(self.manifest_path, verify_files=True)
        self.assertTrue(report["metadata_valid"])
        self.assertTrue(report["files_verified"])
        self.assertFalse(report["admitted"])
        self.assertEqual(len(report["blockers"]), 3)

    def test_files_are_explicitly_unverified_without_flag(self):
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["files_verified"])

    def test_missing_and_unknown_fields_are_rejected(self):
        del self.manifest["head"]["provenance"]
        self.manifest["mystery"] = True
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertTrue(any("missing required" in error for error in report["errors"]))
        self.assertTrue(any("unknown field" in error for error in report["errors"]))

    def test_boolean_schema_version_and_container_enum_values_are_rejected_cleanly(self):
        self.manifest["schema_version"] = True
        self.manifest["evaluation_mode"] = []
        self.manifest["head"]["status"] = {}
        self.manifest["graph"]["layout"] = []
        self.manifest["pretraining"]["overlap"] = {}
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertGreaterEqual(len(report["errors"]), 5)

    def test_unknown_head_and_mutable_revision_are_rejected(self):
        self.manifest["head"]["status"] = "unknown"
        self.manifest["checkpoint"]["revision"] = "main"
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertTrue(any("head.status" in error for error in report["errors"]))
        self.assertTrue(any("immutable hexadecimal" in error for error in report["errors"]))

    def test_placeholder_metadata_and_mode_head_mismatch_are_rejected(self):
        self.manifest["processor"]["source"] = "unknown"
        self.manifest["processor"]["settings"]["resize"] = None
        self.manifest["head"]["type"] = "unknown"
        self.manifest["evaluation_mode"] = "pretrained_classifier"
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertTrue(any("not null/unknown" in error for error in report["errors"]))
        self.assertTrue(any("head.status must agree" in error for error in report["errors"]))

    def test_unknown_pretraining_source_is_explicitly_allowed(self):
        self.manifest["pretraining"]["source"] = "unknown"
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertTrue(report["metadata_valid"], report["errors"])

    def test_duplicate_json_keys_and_invalid_utf8_are_rejected_as_reports(self):
        self.manifest_path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertTrue(any("duplicate JSON key" in error for error in report["errors"]))
        self.manifest_path.write_bytes(bytes([255]))
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])

    def test_shape_logits_and_rgb_contract_are_checked(self):
        self.manifest["graph"]["input"]["shape"] = [1, -1, 3, 8, 8]
        self.manifest["graph"]["output"]["semantics"] = "embedding"
        self.manifest["processor"]["color_space"] = "BGR"
        self.save()
        report = validate_manifest(self.manifest_path)
        self.assertFalse(report["metadata_valid"])
        self.assertTrue(any("positive fixed dimensions" in error for error in report["errors"]))
        self.assertTrue(any("semantics must be logits" in error for error in report["errors"]))
        self.assertTrue(any("color_space must be RGB" in error for error in report["errors"]))

    def test_checksum_and_label_order_are_verified(self):
        (self.root / "labels.txt").write_text("cartwheel\nbrush_hair\n", encoding="utf-8")
        self.save()
        report = validate_manifest(self.manifest_path, verify_files=True)
        self.assertFalse(report["files_verified"])
        self.assertTrue(any("SHA-256 does not match" in error for error in report["errors"]))

    def test_artifact_traversal_is_rejected(self):
        self.manifest["artifacts"]["onnx"]["path"] = "../outside.onnx"
        self.save()
        metadata_report = validate_manifest(self.manifest_path)
        self.assertFalse(metadata_report["metadata_valid"])
        report = validate_manifest(self.manifest_path, verify_files=True)
        self.assertFalse(report["files_verified"])
        self.assertTrue(any("safe relative path" in error for error in report["errors"]))

    def test_nul_artifact_path_is_rejected_as_structured_cli_error(self):
        self.manifest["artifacts"]["onnx"]["path"] = "bad\u0000name.onnx"
        self.save()
        output = io.StringIO()
        from unittest.mock import patch
        with patch("sys.stdout", output):
            exit_code = main(["manifest", str(self.manifest_path), "--verify-files"])
        self.assertEqual(exit_code, 2)
        report = json.loads(output.getvalue())
        self.assertFalse(report["metadata_valid"])
        self.assertFalse(report["files_verified"])
        self.assertTrue(any("safe relative path" in error for error in report["errors"]))


class HmdbSplitTests(unittest.TestCase):
    classes = ["brush_hair", "cartwheel"]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.splits = self.root / "splits"
        self.splits.mkdir()
        self.class_order = self.root / "classes.txt"
        self.class_order.write_text("\n".join(self.classes) + "\n", encoding="utf-8")
        assignments = {
            1: {"clip1.avi": 1, "clip2.avi": 1, "clip3.avi": 2, "clip0.avi": 0},
            2: {"clip1.avi": 2, "clip2.avi": 1, "clip3.avi": 0, "clip0.avi": 1},
            3: {"clip1.avi": 1, "clip2.avi": 0, "clip3.avi": 1, "clip0.avi": 2},
        }
        for split, labels in assignments.items():
            for class_name in self.classes:
                path = self.splits / f"{class_name}_test_split{split}.txt"
                path.write_text("".join(f"{clip} {tag}\n" for clip, tag in labels.items()), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def audit(self, reports=None):
        return audit_hmdb_splits(
            self.splits, self.class_order, reports or [], expected_classes=2,
            synthetic_subset=True,
        )

    def test_official_format_rotating_unused_tags_is_only_synthetic_inventory(self):
        report = self.audit()
        self.assertEqual(report["status"], "synthetic_subset")
        self.assertFalse(report["official_authenticity_verified"])
        self.assertFalse(report["decoding_performed_by_tool"])
        self.assertEqual(report["clip_universe_count"], 8)
        self.assertEqual(report["splits"]["1"]["unused_count"], 2)
        self.assertEqual(report["splits"]["2"]["test_count"], 2)

    def test_decode_reports_compute_common_train_and_test_clips(self):
        all_used = sorted({f"{c}/{clip}" for c in self.classes for clip in ("clip0.avi", "clip1.avi", "clip2.avi", "clip3.avi")})
        report_a = self.root / "a.json"
        report_b = self.root / "b.json"
        report_a.write_text(json.dumps({"candidate_id": "a", "decoded": all_used[:-1], "failures": [{"clip_id": all_used[-1], "reason": "bad decode"}]}), encoding="utf-8")
        report_b.write_text(json.dumps({"candidate_id": "b", "decoded": all_used[1:], "failures": [{"clip_id": all_used[0], "reason": "missing frame"}]}), encoding="utf-8")
        report = self.audit([report_a, report_b])
        self.assertEqual(report["decode_reports"]["status"], "reports_validated")
        self.assertEqual(report["decode_reports"]["common_eligible"], all_used[1:-1])
        self.assertGreater(report["splits"]["1"]["common_eligible_train_count"], 0)
        self.assertGreater(report["splits"]["1"]["common_eligible_test_count"], 0)
        self.assertEqual(report["splits"]["2"]["unused_count"], 2)
        self.assertEqual(report["splits"]["3"]["unused_count"], 2)

    def test_cli_accepts_structurally_validated_decode_report_status(self):
        all_used = sorted({f"{c}/{clip}" for c in self.classes for clip in ("clip0.avi", "clip1.avi", "clip2.avi", "clip3.avi")})
        report_path = self.root / "candidate.json"
        report_path.write_text(json.dumps({"candidate_id": "candidate", "decoded": all_used, "failures": []}), encoding="utf-8")
        output = io.StringIO()
        from unittest.mock import patch
        with patch("sys.stdout", output):
            exit_code = main([
                "hmdb-splits", str(self.splits), "--class-order", str(self.class_order),
                "--decode-report", str(report_path), "--expected-classes", "2", "--synthetic-subset",
            ])
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "synthetic_subset")

    def test_cli_accepts_full_inventory_decode_report_status(self):
        from unittest.mock import patch
        output = io.StringIO()
        report = {"status": "decode_reports_validated", "official_authenticity_verified": False}
        with patch("validate_experiment.audit_hmdb_splits", return_value=report):
            with patch("sys.stdout", output):
                exit_code = main(["hmdb-splits", str(self.splits), "--class-order", str(self.class_order)])
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "decode_reports_validated")

    def test_decode_report_invalid_utf8_is_structured_invalid(self):
        report_path = self.root / "bad.json"
        report_path.write_bytes(bytes([255]))
        report = self.audit([report_path])
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("cannot read decode report" in error for error in report["errors"]))

    def test_duplicate_conflicting_row_is_rejected(self):
        path = self.splits / "brush_hair_test_split1.txt"
        path.write_text(path.read_text() + "clip1.avi 2\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("duplicate clip ID" in error for error in report["errors"]))

    def test_traversal_and_non_bare_paths_are_rejected(self):
        path = self.splits / "brush_hair_test_split1.txt"
        path.write_text("../clip1.avi 1\nclip2.avi 2\nclip3.avi 2\nclip0.avi 0\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("bare clip filename" in error for error in report["errors"]))

    def test_inconsistent_clip_universe_and_missing_class_split_are_rejected(self):
        path = self.splits / "cartwheel_test_split3.txt"
        path.write_text(path.read_text().replace("clip0.avi 0\n", "other.avi 0\n"), encoding="utf-8")
        (self.splits / "brush_hair_test_split2.txt").unlink()
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("missing official split files" in error for error in report["errors"]))
        self.assertTrue(any("same clip universe" in error for error in report["errors"]))

    def test_invalid_tags_are_rejected(self):
        path = self.splits / "brush_hair_test_split1.txt"
        path.write_text(path.read_text().replace("clip1.avi 1", "clip1.avi 3"), encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("tag must be exact token" in error for error in report["errors"]))

    def test_class_order_traversal_and_noncanonical_tag_tokens_are_rejected(self):
        self.class_order.write_text("../brush_hair\ncartwheel\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("safe single path components" in error for error in report["errors"]))
        self.class_order.write_text("\n".join(self.classes) + "\n", encoding="utf-8")
        path = self.splits / "brush_hair_test_split1.txt"
        path.write_text(path.read_text().replace("clip1.avi 1", "clip1.avi +1"), encoding="utf-8")
        report = self.audit()
        self.assertTrue(any("tag must be exact token" in error for error in report["errors"]))

    def test_nul_class_and_clip_names_are_rejected(self):
        self.class_order.write_text("brush_hair\u0000\ncartwheel\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("safe single path components" in error for error in report["errors"]))
        self.class_order.write_text("\n".join(self.classes) + "\n", encoding="utf-8")
        path = self.splits / "brush_hair_test_split1.txt"
        path.write_text(path.read_text() + "bad\u0000name.avi 1\n", encoding="utf-8")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("must not contain NUL" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
