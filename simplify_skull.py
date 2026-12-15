"""批量简化 meshdata/patient_*/skull.stl，保留最大连通区域约 20% 的面。"""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

CODE = Path(__file__).resolve().parent
INPUT = CODE.parent / "meshdata"
OUTPUT = CODE.parent / "skull_reduce"
KEEP_PERCENT = 20

# 支持从系统 Python、IDE 或项目虚拟环境直接运行。
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    python = CODE / ".venv" / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.executable) != python:
        sys.exit(subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np
import pyvista as pv


def largest(mesh):
    """按共享顶点划分，选择三角面数量最多的区域，保持原始坐标。"""
    if not mesh.n_cells or not mesh.is_all_triangles:
        raise ValueError("需要非空的三角网格")
    parts = mesh.connectivity()
    labels = parts.cell_data["RegionId"]
    counts = np.bincount(labels)
    faces = parts.regular_faces[labels == counts.argmax()]
    ids, indices = np.unique(faces, return_inverse=True)
    return pv.PolyData.from_regular_faces(parts.points[ids], indices.reshape(-1, 3))


def simplify(mesh):
    main = largest(mesh)
    reduction = 1 - KEEP_PERCENT / 100
    # 优先修复当前结果，无法通过校验时才从原始主体调整边界权重重试。
    for weight in (1.0, 10.0):
        if weight != 1.0:
            print(f"提高边界权重至 {weight:g} 重试", flush=True)
        reduced = main.decimate(reduction, volume_preservation=True, boundary_weight=weight)
        result = largest(reduced)
        try:
            validate(result)
        except ValueError as exc:
            print(f"{exc}，检查局部悬挂面", flush=True)
            if weight == 1.0:
                problem_edges = nonmanifold_edges(result)
        else:
            return result, main.n_cells

        fixed = remove_flaps(result)
        if fixed is None:
            continue
        try:
            validate(fixed)
        except ValueError as exc:
            print(f"局部修复后仍有异常：{exc}", flush=True)
            continue
        print(f"局部修复：移除 {result.n_cells - fixed.n_cells} 个悬挂面", flush=True)
        return fixed, main.n_cells
    if not problem_edges.n_cells:
        raise ValueError("局部修复和边界权重重试均未通过检查")
    print("两轮检查未通过，从原始主体按权重 1 重试，优先保留异常边附近细节", flush=True)
    result = protected_decimation(main, problem_edges, reduction)
    validate(result)
    return result, main.n_cells


def protected_decimation(main, edges, reduction):
    """用原始主体重新减面。附加的距离标量仅用于 QEM，不写入 STL。"""
    from scipy.spatial import cKDTree
    from vtkmodules.vtkFiltersCore import vtkQuadricDecimation

    # CT 网格单位为毫米。3 mm 内的标量由边中点向外衰减，区外为零。
    centers = edges.cell_centers().points
    distances, _ = cKDTree(centers).query(main.points, distance_upper_bound=3.0)
    source = main.copy()
    source["protection"] = np.maximum(0, 1 - distances / 3.0) ** 2
    source.set_active_scalars("protection")
    # 直接使用 PyVista 底层的 VTK，以便对平坦区域的线性系统启用正则化。
    qem = vtkQuadricDecimation()
    qem.SetInputData(source)
    qem.SetTargetReduction(reduction)
    qem.SetVolumePreservation(True)
    qem.SetBoundaryWeightFactor(1.0)
    qem.SetRegularize(True)
    qem.SetRegularization(0.001)
    qem.SetAttributeErrorMetric(True)
    qem.SetScalarsWeight(10.0)
    qem.Update()
    result = largest(pv.wrap(qem.GetOutput()))
    if abs(result.n_cells - main.n_cells * (1 - reduction)) > max(2, main.n_cells * 0.00005):
        raise ValueError("局部保护后未达到目标保留比例")
    return result


def remove_flaps(mesh):
    """只处理三面共边且多余面两侧均悬空的情况，避免切开连续骨面。"""
    faces = mesh.regular_faces
    # 每行对应有向边 01、12、20，用无向键统计各边的共享面数。
    ends = np.roll(faces, -1, axis=1)
    keys = np.minimum(faces, ends).astype(np.int64) * mesh.n_points + np.maximum(faces, ends)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    edge_ids = inverse.reshape(faces.shape)
    degree = counts[edge_ids]
    bad = np.flatnonzero(counts > 2)
    if not bad.size or np.any(counts[bad] != 3):
        return None
    tips = (degree == 3) & ((degree == 1).sum(axis=1) == 2)[:, None]
    rows, cols = np.nonzero(tips)
    if not np.array_equal(np.sort(edge_ids[tips]), bad):
        return None  # 每条异常边必须恰好有一个候选面
    # 第三个顶点只能被悬挂面本身使用，剩下两面沿共边的方向必须相反。
    apex = faces[rows, (cols + 2) % 3]
    if np.any(np.bincount(faces.ravel())[apex] != 1):
        return None
    remaining = (degree == 3) & ~tips
    forward = remaining & (faces < ends)
    if not np.array_equal(np.sort(edge_ids[forward]), bad):
        return None
    kept = np.delete(faces, rows, axis=0)
    ids, indices = np.unique(kept, return_inverse=True)
    fixed = pv.PolyData.from_regular_faces(mesh.points[ids], indices.reshape(-1, 3))
    if fixed.n_open_edges != mesh.n_open_edges - 2 * len(rows):
        return None
    return fixed


def nonmanifold_edges(mesh):
    return mesh.extract_feature_edges(
        boundary_edges=False, feature_edges=False, manifold_edges=False,
        non_manifold_edges=True,
    )


def validate(mesh):
    if not mesh.n_cells or not np.isfinite(mesh.points).all():
        raise ValueError("输出为空或存在无效坐标")
    if mesh.connectivity().cell_data["RegionId"].max() != 0:
        raise ValueError("输出仍有多个连通区域")
    nonmanifold = nonmanifold_edges(mesh).n_cells
    areas = mesh.compute_cell_sizes(length=False, volume=False)["Area"]
    degenerate = np.count_nonzero(areas <= 0)
    if nonmanifold or degenerate:
        raise ValueError(f"非流形边 {nonmanifold} 条，零面积面片 {degenerate} 个")


def process(source, target):
    mesh = pv.read(source).triangulate()
    result, main_count = simplify(mesh)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 在临时目录中写出并回读，防止中断或校验失败留下不完整的正式文件。
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        result.save(temp, recompute_normals=False)
        saved = pv.read(temp)
        if saved.n_cells != result.n_cells or saved.n_points != result.n_points:
            raise ValueError("STL 回读后顶点或面数有变化")
        validate(saved)
        if target.exists():
            raise FileExistsError(target)
        temp.rename(target)
    print(f"完成  {target.name}  原始 {mesh.n_cells:,} 面，去除 {mesh.n_cells-main_count:,} 个离散面，"
          f"主体 {main_count:,} -> {saved.n_cells:,} 面（{saved.n_cells/main_count:.2%}），"
          f"{saved.n_points:,} 顶点", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patients", nargs="*", help="指定病例，如 002 007 或 patient_002，默认全部")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不写文件")
    args = parser.parse_args()
    folders = {p.name: p for p in sorted(INPUT.glob("patient_*")) if p.is_dir()}
    if not folders:
        parser.error(f"未找到病例目录：{INPUT}")
    names = list(folders)
    if args.patients:
        names = list(dict.fromkeys("patient_" + p.removeprefix("patient_") for p in args.patients))
        missing = [name for name in names if name not in folders]
        if missing:
            parser.error("未找到病例：" + ", ".join(missing))

    print(f"输入 {INPUT}  输出 {OUTPUT}  主体保留 {KEEP_PERCENT}%")
    done = skipped = 0
    failed = []
    for i, name in enumerate(names, 1):
        source = folders[name] / "skull.stl"
        target = OUTPUT / f"{name}.stl"
        print(f"[{i}/{len(names)}] {name}", end="  ", flush=True)
        try:
            if not source.is_file():
                raise FileNotFoundError(source)
            if target.is_file():
                skipped += 1
                print("已存在，跳过")
                continue
            if args.dry_run:
                print(f"待生成 {target.name}")
            else:
                process(source, target)
            done += 1
        except Exception as exc:
            failed.append(name)
            print(f"失败：{exc}", flush=True)
    label = "待处理" if args.dry_run else "完成"
    print(f"{label} {done}，跳过 {skipped}，失败 {len(failed)}")
    if failed:
        print("失败病例：" + ", ".join(failed))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
