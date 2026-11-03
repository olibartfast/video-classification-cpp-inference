"""Dependency-free synthetic ONNX fixture and native-video CLI integration."""
import pathlib
import struct
import subprocess
import sys
import tempfile

def varint(n):
    out = bytearray()
    while n > 127:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)

def integer(field, n):
    return varint(field << 3) + varint(n)

def blob(field, data):
    if isinstance(data, str):
        data = data.encode()
    return varint((field << 3) | 2) + varint(len(data)) + data

def value(name, shape):
    dims = b"".join(blob(1, integer(1, d) if isinstance(d, int) else blob(2, d)) for d in shape)
    tensor = integer(1, 1) + blob(2, dims)
    return blob(1, name) + blob(2, blob(1, tensor))

def model(layout="NTCHW", dynamic=False, embedding=False):
    shape = {"NTCHW": [1, 2, 3, 2, 2], "NCTHW": [1, 3, 2, 2, 2], "NTHWC": [1, 2, 2, 2, 3]}[layout]
    temporal = 2 if layout == "NCTHW" else 1
    if dynamic:
        shape[temporal] = "frames"
    axes = {"NTCHW": [1, 3, 4], "NCTHW": [2, 3, 4], "NTHWC": [1, 2, 3]}[layout]
    attrs = blob(5, blob(1, "axes") + b"".join(integer(8, x) for x in axes) + integer(20, 7))
    attrs += blob(5, blob(1, "keepdims") + integer(3, 0) + integer(20, 2))
    node = blob(1, "clip") + blob(2, "logits") + blob(4, "Identity" if embedding else "ReduceMean")
    if not embedding:
        node += attrs
    graph = blob(1, node) + blob(2, "synthetic_video_classifier")
    graph += blob(11, value("clip", shape)) + blob(12, value("logits", shape if embedding else [1, 3]))
    return integer(1, 8) + blob(7, graph) + blob(8, integer(2, 13))

def main():
    app = str(pathlib.Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        labels = root / "labels.txt"
        labels.write_text("red\ngreen\nblue\n")
        for i in range(2):
            (root / f"frame{i:02}.ppm").write_bytes(b"P6\n4 4\n255\n" + bytes([255, 0, 0]) * 16)
        video = str(root / "frame%02d.ppm")
        graph = root / "model.onnx"
        def run(options=(), ok=True, source=video):
            result = subprocess.run([app, str(graph), source, str(labels), *options], capture_output=True, text=True)
            if (result.returncode == 0) != ok:
                raise AssertionError(result.stdout + result.stderr)
            return result
        for layout in ("NTCHW", "NCTHW", "NTHWC"):
            graph.write_bytes(model(layout))
            for family in ("videomae", "vivit", "timesformer", "pe_video", "vjepa2", "videoprism"):
                result = run(["--family", family, "--layout", layout])
                if result.stdout.splitlines()[0].split("\t")[1] != "red":
                    raise AssertionError(result.stdout)
        import json
        override = root / "preprocess.json"
        override.write_text(json.dumps({"shortest_edge": 0, "interpolation": 1, "rescale": 1 / 255, "offset": 0, "mean": [2, 0, 0], "std": [1, 1, 1]}))
        graph.write_bytes(model())
        changed = run(["--family", "videomae", "--config", str(override)])
        if changed.stdout.splitlines()[0].split("\t")[1] != "green":
            raise AssertionError("Preprocessing override ignored")
        override.write_text(json.dumps({"shortest_edge": 0, "interpolation": 1, "rescale": 1 / 255, "offset": 0, "mean": [0, 0, 0], "std": [0, 1, 1]}))
        run(["--family", "videomae", "--config", str(override)], ok=False)
        graph.write_bytes(model(dynamic=True))
        run(["--family", "videomae"], ok=False)
        run(["--family", "videomae", "--frames", "4"])
        graph.write_bytes(model())
        run(["--family", "videomae", "--frames", "4"], ok=False)
        run(["--family", "invalid"], ok=False)
        run(["--family", "videomae", "--repeat", "0"], ok=False)
        run(["--family", "videomae"], ok=False, source=str(root / "missing.mp4"))
        tensor = root / "clip.f32"
        tensor.write_bytes(struct.pack("<24f", *([0.0] * 24)))
        run(["--tensor"], source=str(tensor))
        tensor.write_bytes(b"x")
        run(["--tensor"], ok=False, source=str(tensor))
        graph.write_bytes(model(embedding=True))
        run(["--family", "videomae"], ok=False)
        graph.write_bytes(model())
        labels.write_text("one\n")
        run(["--family", "videomae"], ok=False)
    print("native CLI: six families, three layouts, dynamic frames and failures passed")

if __name__ == "__main__":
    main()
