# Local experiment admission and HMDB split checks

`scripts/validate_experiment.py` is a standard-library-only local audit tool for T1–T2. It does not download models or datasets, decode clips, inspect ONNX graphs, run inference, or make an experiment admissible.

## Candidate manifest v1

Run a declaration check, then optionally verify referenced files:

```bash
python3 scripts/validate_experiment.py manifest path/to/manifest.json
python3 scripts/validate_experiment.py manifest path/to/manifest.json --verify-files
```

The version-1 manifest has `schema_version: 1` and requires a candidate ID and evaluation mode (`pretrained_classifier` or `supervised_probe`); immutable 40- or 64-digit hexadecimal checkpoint and source-code revisions; processor name/source/revision, RGB settings; fixed temporal frame count, sampling and rounding; pooling; and a head status/type/provenance with `embedded: true`. The head must be `pretrained` for a pretrained classifier and `trained` for a supervised probe. Ordered unique classes must match the declared `[1, class_count]` float32 logits output. The declared input must be a fixed batch-one float32 rank-5 RGB tensor in `NTCHW`, `NCTHW`, or `NTHWC` layout, with its temporal dimension matching the frame count. Pretraining source, dataset, overlap (`known` or explicit `unknown`) and notes are recorded.

Artifacts name relative paths and lowercase SHA-256 digests for the ONNX graph, labels file and checkpoint. Artifact paths must be safe relative paths without traversal. `--verify-files` resolves them under the manifest directory, streams each digest, and checks that label-file order exactly matches the manifest. Without the flag, `files_verified` is false. Even a metadata-valid manifest with matching files always reports `admitted: false`: graph inspection, C++ preprocessing/logit parity and a real-model smoke remain independent gates. Unknown fields, missing declarations, non-immutable revisions, embedding-shaped output semantics, and file/hash/label mismatches fail closed.

## HMDB-51 official split inventory

Supply the official split directory and a class-order file with one class name per line:

```bash
python3 scripts/validate_experiment.py hmdb-splits path/to/testTrainMulti_7030_splits \
  --class-order path/to/class-order.txt
```

The parser follows [PyTorchVideo's HMDB-51 split reader](https://pytorchvideo.readthedocs.io/en/latest/_modules/pytorchvideo/data/hmdb51.html): files are named `<class>_test_split1.txt` through `split3.txt`, and each row is `<bare_filename.avi> <tag>`. Tags are exactly `0` unused, `1` train, or `2` test. The tool canonicalizes each row to `<class>/<filename>`, rejects traversal, duplicates, malformed tags and class mismatches, requires all three splits and the same all-listed clip universe, checks per-split class coverage and train/test disjointness, and preserves train/test IDs for each split. Unused tag-0 rows may rotate between splits.

Optional candidate decode reports are passed one per candidate:

```bash
python3 scripts/validate_experiment.py hmdb-splits path/to/splits \
  --class-order path/to/class-order.txt \
  --decode-report path/to/candidate-a-decodes.json \
  --decode-report path/to/candidate-b-decodes.json
```

Each report has `candidate_id`, a `decoded` list of canonical clip IDs, and a `failures` list of `{ "clip_id": "Class/name.avi", "reason": "..." }` objects. Reports must classify every clip assigned to train or test in any split exactly once. Output includes the cross-candidate common eligible IDs and each split's common train/test IDs. These are supplied declarations validated for consistency; the tool itself does not decode videos. Without reports, the result is `inventory_only`; with complete reports it is `decode_reports_validated`. Neither proves official dataset authenticity: output keeps `official_authenticity_verified` and `decoding_performed_by_tool` false.

Smaller class counts require both `--expected-classes N` and `--synthetic-subset`; outputs are labeled `synthetic_subset`. The unit fixtures use a two-class synthetic inventory only. A pinned official-format HMDB split archive was separately acquired and audited as an inventory; this does not authenticate the archive cryptographically or provide/decode any video clips. The real classifier candidate's model files are recorded only in the ignored local result directory and are not checked into the repository.
