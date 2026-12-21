"""将正式 055 3.0 模板拟合到已对齐的高精度人脸，坐标为 LPS 毫米。

VS Code 直接运行本文件，在终端输入病例编号。也可通过命令行运行：
python -B code/run_spare.py 004 005
python -B code/run_spare.py --all
python -B code/run_spare.py test
python -B code/run_spare.py --check

每例独立从同一模板开始。已有结果只校验，不覆盖。--all 不包含 patient_test。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    python = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.executable) != python:
        sys.exit(subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import reference, vtkIdList
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator, vtkTriangle
from vtkmodules.vtkIOGeometry import vtkSTLReader
from vtkmodules.vtkIOPLY import vtkPLYReader

import build_template as template


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "bin/spare/spare.exe"
PLY = template.OUTPUT / "template.ply"
NPZ = template.OUTPUT / "template.npz"
OUTPUT = ROOT / "face_spared"
PARAMS = ("10", "0.01", "0.0001", "500", "200", "1")
SAMPLES = 50_000
SEED = 55001


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mesh(path):
    reader = vtkPLYReader() if path.suffix == ".ply" else vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    cells = mesh.GetPolys()
    if (reader.GetErrorCode() or not mesh.GetNumberOfPoints() or not mesh.GetNumberOfPolys()
            or not np.all(np.diff(vtk_to_numpy(cells.GetOffsetsArray())) == 3)):
        raise ValueError(f"无法读取三角网格 {path}")
    v = vtk_to_numpy(mesh.GetPoints().GetData())
    f = vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1, 3)
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"网格坐标或索引无效 {path}")
    return mesh, v, f


def inputs(case):
    target = ROOT / "face_aligned" / case / "face.stl"
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in (PLY, NPZ, target, EXE)}
    source = read_mesh(PLY)
    with np.load(NPZ, allow_pickle=False) as saved:
        for key, data in zip(("vertices", "faces"), source[1:]):
            np.testing.assert_array_equal(saved[key], data)
        digest = hashlib.sha256(saved["vertices"].tobytes() + saved["faces"].tobytes())
        if (digest.hexdigest() != saved["template_hash"].item()
                or digest.hexdigest() != template.TEMPLATE_HASH
                or saved["template_id"].item() != template.TEMPLATE_ID
                or saved["parent_template_hash"].item() != template.RIM2_HASH
                or saved["coordinate_system"].item() != "LPS" or saved["unit"].item() != "mm"):
            raise ValueError(f"请检查正式模板 {template.TEMPLATE_ID} 的版本、哈希、坐标系和单位")
        np.testing.assert_array_equal(saved["normals"], vtk_to_numpy(source[0].GetPointData().GetNormals()))
        meta = {k: saved[k].item() for k in ("template_id", "template_hash", "source_patient",
                                             "reference_patient", "coordinate_system", "unit")}
    goal = read_mesh(target)
    if target.stat().st_size != 84 + 50 * len(goal[2]):
        raise ValueError("高精度 STL 面数或文件长度异常")
    return target, hashes, source, goal, meta


def register(folder, target, source, goal, threads):
    """仅调用一次非刚性拟合。目标已经变换至 019 空间。"""
    log = folder / "run.log"
    # OpenMesh 在 Windows 上用窄字符路径，工作目录以上可能包含中文。
    cmd = [EXE, os.path.relpath(PLY, folder), os.path.relpath(target, folder), "fit", *PARAMS]
    with log.open("xb") as stream:
        start = perf_counter()
        proc = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                              env=dict(os.environ, OMP_NUM_THREADS=str(threads)), timeout=1800)
        seconds = perf_counter() - start
    text = log.read_text(encoding="utf-8", errors="replace")
    print(text[-1500:], flush=True)
    counts = re.findall(r"Vertex\s*:\s*(\d+);\s*Face\s*:\s*(\d+)", text)
    expected = [(str(len(v)), str(len(f))) for _, v, f in (source, goal)]
    if (proc.returncode or "Registration done!" not in text or counts != expected
            or not (folder / "fit_res.ply").stat().st_size
            or not (folder / "fit_params.txt").stat().st_size):
        raise RuntimeError(f"SPARE 输入或运行异常，返回码 {proc.returncode}，读入规模 {counts}")
    times = re.search(r"initialize time\s*:\s*([\d.eE+-]+).*?running time\s*=\s*([\d.eE+-]+)", text)
    return dict(spare_wall_s=seconds, init_s=float(times[1]) if times else None,
                nonrigid_s=float(times[2]) if times else None)


def sample_surface(v, f):
    """按面积均匀取点，固定种子，返回毫米坐标。"""
    a, b, c = v.astype(float)[f].transpose(1, 0, 2)
    weights = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(f), SAMPLES, p=weights / weights.sum())
    u, w = rng.random((2, SAMPLES, 1))
    s = np.sqrt(u)
    return (1 - s) * a[idx] + s * ((1 - w) * b[idx] + w * c[idx])


def locator(mesh):
    tree = vtkStaticCellLocator()
    tree.SetDataSet(mesh)
    tree.BuildLocator()
    return tree


def distances(tree, points):
    # 查询最近三角面上的连续位置，避免把顶点密度差异当成拟合误差。
    closest, cell = [0., 0., 0.], vtkGenericCell()
    face, sub, squared = reference(0), reference(0), reference(0.)
    out = np.empty(len(points))
    for i, point in enumerate(points):
        tree.FindClosestPoint(point, closest, cell, face, sub, squared)
        out[i] = squared.get()
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ValueError("点到面距离异常")
    return np.sqrt(out)


def central(points):
    # 事先固定的 019 空间前脸窗口，沿用模板筛选范围，非人工解剖分区。
    x, y, z = points.T
    return (abs(x) <= 56) & (y < -190) & (z >= -842) & (z <= -701)


def summarize(d):
    return dict(n=len(d), mean_mm=float(d.mean()), median_mm=float(np.median(d)),
                p95_mm=float(np.percentile(d, 95)), max_mm=float(d.max()),
                **{f"within_{mm}mm_pct": float(np.mean(d <= mm) * 100) for mm in (1, 2, 5)})


def surface_qc(source, fit, goal):
    target_tree = locator(goal[0])
    y = sample_surface(*goal[1:])
    result = {}
    for name, (mesh, v, f) in (("before", source), ("after", fit)):
        x = sample_surface(v, f)
        forward = distances(target_tree, x)
        reverse = distances(locator(mesh), y)
        result[name] = {}
        for region, a, b in (("full", forward, reverse),
                             ("central", forward[central(x)], reverse[central(y)])):
            result[name][region] = dict(mesh_to_target=summarize(a), target_to_mesh=summarize(b),
                                        symmetric_mean_mm=float((a.mean() + b.mean()) / 2))
    return result, distances(target_tree, fit[1])


def intersections(mesh, vertices, faces):
    """仅检测不共享顶点的三角面对。用包围盒过滤后再做三角形相交测试。"""
    tree = locator(mesh)
    tri = vertices.astype(float)[faces]
    lo, hi = tri.min(1), tri.max(1)
    boxes = np.stack((lo, hi), axis=2).reshape(-1, 6)
    ids = vtkIdList()
    hits = []
    for start in range(0, len(faces), 2000):
        left, right = [], []
        for i in range(start, min(len(faces), start + 2000)):
            tree.FindCellsWithinBounds(boxes[i], ids)
            neighbors = [j for k in range(ids.GetNumberOfIds()) if (j := ids.GetId(k)) > i]
            left.extend([i] * len(neighbors))
            right.extend(neighbors)
        if not left:
            continue
        a, b = np.array(left), np.array(right)
        overlap = ((lo[a] <= hi[b]) & (hi[a] >= lo[b])).all(1)
        a, b = a[overlap], b[overlap]
        separate = ~(faces[a, :, None] == faces[b, None, :]).any((1, 2))
        for i, j in zip(a[separate], b[separate]):
            if vtkTriangle.TrianglesIntersect(*tri[i], *tri[j]):
                hits.append((i, j))
    return np.asarray(hits, dtype=np.int32).reshape(-1, 2)


def export(folder, case, source, meta):
    _, v, f = read_mesh(folder / "fit_res.ply")
    base, faces = source[1], source[2].astype("<i4")
    np.testing.assert_array_equal(f, faces, err_msg="SPARE 输出面索引或绕向改变")
    if v.shape != base.shape:
        raise ValueError("源顶点数量改变")
    # 用最终坐标重算法向，三种格式使用同一份单精度坐标和面序。
    normals, boundary, sharp = template.mesh_attributes(v, faces)
    template.write_ply(folder / "face.ply", v, normals, faces)
    fit = read_mesh(folder / "face.ply")
    np.testing.assert_array_equal(fit[1], v)
    np.testing.assert_array_equal(fit[2], faces)
    with (folder / "face.stl").open("xb") as out:
        out.write(template.stl_bytes(v, faces, "SPARE"))
    pairs = intersections(*fit)
    flags = np.zeros(len(v), dtype=bool)
    flags[faces[pairs.ravel()]] = True
    quality = dict(vertices=len(v), triangles=len(faces), boundary_vertices=int(boundary.sum()),
                   topology_identical=True, degenerate_faces=0, sharp_edges=len(sharp),
                   intersecting_pairs=len(pairs), intersection_vertices=int(flags.sum()),
                   central_intersection_vertices=int(central(v[flags]).sum()))
    arrays = dict(vertices=v, faces=faces, normals=normals, displacement=v - base,
                  boundary_mask=boundary, sharp_edges=sharp, intersecting_faces=pairs,
                  intersection_mask=flags, case_id=case, **meta)
    return fit, arrays, quality


def verify(folder, source, hashes, case, meta):
    report = json.loads((folder / "qc/metrics.json").read_text(encoding="utf-8"))
    if report["case_id"] != case or report["input_sha256"] != hashes:
        raise ValueError("输入哈希或病例编号与保存的结果不一致")
    with np.load(folder / "face.npz", allow_pickle=False) as saved:
        for key, value in meta.items():
            if saved[key].item() != value or report[key] != value:
                raise ValueError(f"结果与正式模板不匹配：{key}")
        if saved["target_sha256"].item() != hashes[f"face_aligned/{case}/face.stl"]:
            raise ValueError("目标人脸哈希不匹配")
        v, f = saved["vertices"], saved["faces"]
        if saved["case_id"].item() != case or v.shape != source[1].shape:
            raise ValueError("输出病例编号或顶点数量不一致")
        np.testing.assert_array_equal(f, source[2])
        np.testing.assert_allclose(source[1] + saved["displacement"], v, atol=1e-5, rtol=0)
        mesh, pv, pf = read_mesh(folder / "face.ply")
        np.testing.assert_array_equal(pv, v)
        np.testing.assert_array_equal(pf, f)
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPointData().GetNormals()), saved["normals"])
        _, sv, sf = read_mesh(folder / "face.stl")
        np.testing.assert_array_equal(sv[sf], v[f])
    for name, digest in report["output_sha256"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"输出哈希变化 {name}")
    return report


def run(case, threads, check):
    start = perf_counter()
    final = OUTPUT / case
    if final.exists() and not check:
        raise FileExistsError(f"{final} 已存在，不覆盖。可用 --check 校验。")
    target, hashes, source, goal, meta = inputs(case)
    if check:
        return verify(final, source, hashes, case, meta)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT, prefix=f".{case}_") as tmp:
        folder = Path(tmp) / case
        qc = folder / "qc"
        qc.mkdir(parents=True)
        timing = register(folder, target, source, goal, threads)
        print(f"SPARE 耗时 {timing['spare_wall_s']:.2f} 秒，开始回读和质检。", flush=True)
        fit, arrays, quality = export(folder, case, source, meta)
        surface, residual = surface_qc(source, fit, goal)
        np.savez_compressed(folder / "face.npz", **arrays, distance_to_target_mm=residual,
                            target_sha256=hashes[target.relative_to(ROOT).as_posix()])
        for name in ("run.log", "fit_params.txt"):
            (folder / name).rename(qc / name)
        # 原版 ASCII PLY 仅作为中间结果，已由 face.ply 保留相同坐标和拓扑。
        (folder / "fit_res.ply").rename(Path(tmp) / "fit_res.ply")
        if any(sha(ROOT / name) != value for name, value in hashes.items()):
            raise RuntimeError("运行期间输入文件发生变化")
        outputs = {name: sha(folder / name) for name in ("face.ply", "face.stl", "face.npz")}
        report = dict(case_id=case, **meta, input_sha256=hashes, output_sha256=outputs,
                      threads=threads, parameters=PARAMS, timing=timing, geometry=quality,
                      target_vertices=len(goal[1]), target_triangles=len(goal[2]),
                      samples_per_surface=SAMPLES, seed=SEED, surface=surface,
                      central_window_mm="abs(x)<=56, y<-190, -842<=z<=-701",
                      landmark_validation="not assessed")
        timing["through_export_and_qc_s"] = perf_counter() - start
        (qc / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        verify(folder, source, hashes, case, meta)
        folder.rename(final)
    return report


def select_cases(args, parser):
    if args.all and args.cases:
        parser.error("--all 不能与病例编号同时使用")
    if not args.cases and not args.all and not args.check:
        try:
            args.cases = input("输入病例编号（如 004 或 004 005），all 处理全部编号病例，check 校验已有结果：").split()
        except EOFError:
            parser.error("请在终端输入编号，或通过命令行指定病例")
        if args.cases == ["all"]:
            args.all = True
        elif args.cases == ["check"]:
            args.cases, args.check = [], True
    if args.all or (args.check and not args.cases):
        folder = ROOT / "face_aligned" if args.all else OUTPUT
        pattern = r"patient_[0-9]{3}" if args.all else r"patient_(?:[0-9]{3}|test)"
        return sorted(p.name for p in folder.iterdir() if p.is_dir() and re.fullmatch(pattern, p.name))
    cases = []
    for token in args.cases:
        match = re.fullmatch(r"(?:patient_)?([0-9]{1,3}|test)", token)
        if not match:
            parser.error(f"无效病例编号 {token}，请用 004、patient_004 或 test")
        case = "patient_" + match[1].zfill(3)
        if case not in cases:
            cases.append(case)
    return cases


def print_report(case, report):
    print(f"三种格式已校验：{OUTPUT / case}")
    pairs = report["geometry"]["intersecting_pairs"]
    if pairs:
        print(f"注意：{case} 检出 {pairs} 对自交三角面，请复核局部网格。")
    print(report["timing"], report["geometry"])
    for region in ("full", "central"):
        a, b = (report["surface"][phase][region]["symmetric_mean_mm"] for phase in ("before", "after"))
        print(f"{region} 双向表面均距 {a:.4f} -> {b:.4f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help="一个或多个编号，空格分隔")
    parser.add_argument("--all", action="store_true", help="遍历 face_aligned 中的三位编号病例，不含 test")
    parser.add_argument("--threads", type=int, default=16, help="OpenMP 线程数，默认 16")
    parser.add_argument("--check", action="store_true", help="只读校验，未指定编号时检查所有已有结果")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("线程数须为正整数")
    cases = select_cases(args, parser)
    if not cases:
        parser.error("未选择病例")
    failed = []
    generated = checked = 0
    print(f"模板 {template.TEMPLATE_ID}，输出 {OUTPUT}")
    for i, case in enumerate(cases, 1):
        check = args.check or (OUTPUT / case).exists()
        print(f"[{i}/{len(cases)}] {case} {'校验' if check else '开始拟合'}", flush=True)
        try:
            report = run(case, args.threads, check)
            print_report(case, report)
        except (OSError, ValueError, RuntimeError, AssertionError, KeyError, subprocess.TimeoutExpired) as exc:
            print(f"{case} 未通过：{exc}", file=sys.stderr, flush=True)
            failed.append(case)
            continue
        if check:
            checked += 1
        else:
            generated += 1
    print(f"新生成 {generated} 例，已有结果校验通过 {checked} 例，失败 {len(failed)} 例")
    if failed:
        parser.exit(1, f"请复核：{', '.join(failed)}\n")


if __name__ == "__main__":
    main()
