"""Run only the upstream SPARE test1 example, or verify its saved output."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "third_party/spare/data/test1"
EXE = ROOT / "bin/spare/spare.exe"
OUTPUT = ROOT / "build/demo"


def read_obj(path):
    # The test1 OBJ files use plain 1-based face indices.
    lines = path.read_text(encoding="ascii").splitlines()
    vertices = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
    faces = np.array([s.split()[1:] for s in lines if s.startswith("f ")], int) - 1
    return vertices, faces


def read_ply(path):
    with path.open(encoding="ascii") as f:
        if f.readline().strip() != "ply" or f.readline().strip() != "format ascii 1.0":
            raise ValueError(f"Expected the test1 ASCII PLY format in {path}")
        counts = {}
        for line in f:
            if line.startswith("element "):
                _, key, number = line.split()
                counts[key] = int(number)
            if line.strip() == "end_header":
                break
        values = np.loadtxt(f, max_rows=counts["vertex"], ndmin=2)
        polygons = np.loadtxt(f, dtype=int, ndmin=2)
    if values.shape != (11292, 6) or not np.isfinite(values).all():
        raise ValueError(f"Invalid vertices or normals in {path}")
    if polygons.shape != (22516, 4) or counts["face"] != len(polygons) or not (polygons[:, 0] == 3).all():
        raise ValueError(f"Invalid triangles in {path}")
    return values, polygons[:, 1:]


def verify(directory):
    source, faces = read_obj(DEMO / "source.obj")
    target, target_faces = read_obj(DEMO / "target.obj")
    reference, reference_faces = read_ply(DEMO / "our_res.ply")
    result, result_faces = read_ply(directory / "fit_res.ply")
    if not all(np.array_equal(faces, f) for f in (target_faces, reference_faces, result_faces)):
        raise ValueError("test1 face indices or winding changed")
    if not (directory / "fit_params.txt").stat().st_size:
        raise ValueError("Missing parameters")
    if "Registration done!" not in (directory / "run.log").read_text(errors="replace"):
        raise ValueError("Missing registration completion message")
    # Absolute tolerances for this unit-scale example only, not clinical thresholds.
    np.testing.assert_allclose(result[:, :3], reference[:, :3], atol=2e-6, rtol=0)
    np.testing.assert_allclose(result[:, 3:], reference[:, 3:], atol=2e-5, rtol=0)

    def rmse(points):
        return float(np.sqrt(np.mean(np.sum((points - target) ** 2, axis=1))))

    before, after = rmse(source), rmse(result[:, :3])
    if not after < before:
        raise ValueError("No improvement in test1 corresponding-vertex RMSE")
    return dict(example="test1", vertices=len(source), triangles=len(faces),
                identical_face_indices=True, units="test1 native coordinates",
                vertex_rmse_before=before, vertex_rmse_after=after,
                max_abs_coordinate_diff_vs_reference=float(abs(result[:, :3] - reference[:, :3]).max()),
                max_abs_normal_diff_vs_reference=float(abs(result[:, 3:] - reference[:, 3:]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read the initial build/demo result without writing")
    options = parser.parse_args()
    if options.check_only:
        print(json.dumps(verify(OUTPUT), indent=2))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="test1_", dir=OUTPUT))
    print(directory, flush=True)
    args = [EXE, DEMO / "source.obj", DEMO / "target.obj", directory / "fit",
            "10", "0.01", "0.0001", "500", "200", "1"]
    with (directory / "run.log").open("xb") as log:
        start = time.perf_counter()
        subprocess.run(args, cwd=directory, env=dict(os.environ, OMP_NUM_THREADS="16"),
                       check=True, timeout=480, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
    report = verify(directory)
    report["wall_seconds"] = elapsed
    summary = json.dumps(report, indent=2)
    (directory / "verification.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
