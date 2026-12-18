"""批量简化 meshdata/patient_*/face.stl，输出 face_reduce/patient_*.stl。"""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

CODE = Path(__file__).resolve().parent
INPUT = CODE.parent / "meshdata"
OUTPUT = CODE.parent / "face_reduce"
KEEP_PERCENT = 10
PROTECTION_RADIUS_MM = 4.0
PROTECTION_WEIGHT = 100.0
MAX_PROTECTION_ROUNDS = 3

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    python = CODE / ".venv" / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.executable) != python:
        sys.exit(subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))

import pyvista as pv
from simplify_skull import largest, nonmanifold_edges, protected_decimation, remove_flaps, validate


def simplify(mesh):
    """保留人脸主体，先做标准 QEM，仅在校验失败时修复或重试。"""
    main = largest(mesh)
    reduction = 1 - KEEP_PERCENT / 100
    problem_edges = None
    for weight in (1.0, 10.0):
        if weight != 1.0:
            print(f"提高边界权重至 {weight:g} 重试", flush=True)
        result = largest(main.decimate(reduction, volume_preservation=True, boundary_weight=weight))
        try:
            validate(result)
            return result, main.n_cells
        except ValueError as exc:
            print(f"{exc}，检查局部悬挂面", flush=True)
        if problem_edges is None:
            problem_edges = nonmanifold_edges(result)
        fixed = remove_flaps(result)
        if fixed is not None:
            try:
                validate(fixed)
            except ValueError as exc:
                print(f"局部修复后仍有异常：{exc}", flush=True)
            else:
                print(f"局部修复：移除 {result.n_cells - fixed.n_cells} 个悬挂面", flush=True)
                return fixed, main.n_cells

    if not problem_edges.n_cells:
        raise ValueError("局部修复和边界权重重试均未通过检查")
    print("从原始主体重试，优先保留异常边附近细节", flush=True)
    try:
        result = protected_decimation(main, problem_edges, reduction)
        validate(result)
    except ValueError as exc:
        print(f"单轮保护未通过：{exc}，开始动态局部保护", flush=True)
        result = adaptive_decimation(main, problem_edges, reduction)
    return result, main.n_cells


def adaptive_decimation(main, edges, reduction):
    """累计异常边中点，每轮都从原始主体减面，避免叠加几何误差。"""
    import numpy as np
    from scipy.spatial import cKDTree
    from vtkmodules.vtkFiltersCore import vtkQuadricDecimation

    centers = edges.cell_centers().points
    source = main.copy()
    for step in range(1, MAX_PROTECTION_ROUNDS + 1):
        distances, _ = cKDTree(centers).query(main.points, distance_upper_bound=PROTECTION_RADIUS_MM)
        source["protection"] = np.maximum(0, 1 - distances / PROTECTION_RADIUS_MM) ** 2
        source.set_active_scalars("protection")
        qem = vtkQuadricDecimation()
        qem.SetInputData(source)
        qem.SetTargetReduction(reduction)
        qem.SetVolumePreservation(True)
        qem.SetBoundaryWeightFactor(1.0)
        qem.SetRegularize(True)
        qem.SetRegularization(0.001)
        qem.SetAttributeErrorMetric(True)
        qem.SetScalarsWeight(PROTECTION_WEIGHT)
        qem.Update()
        result = largest(pv.wrap(qem.GetOutput()))
        remaining = nonmanifold_edges(result)
        print(f"动态保护第 {step} 轮，剩余非流形边 {remaining.n_cells} 条", flush=True)
        if not remaining.n_cells:
            validate(result)
            return result
        centers = np.vstack((centers, remaining.cell_centers().points))
    raise ValueError(f"动态保护 {MAX_PROTECTION_ROUNDS} 轮后仍有 {remaining.n_cells} 条非流形边")


def process(source, target):
    mesh = pv.read(source).triangulate()
    result, main_count = simplify(mesh)
    if abs(result.n_cells - main_count * KEEP_PERCENT / 100) > max(2, main_count * 0.00005):
        raise ValueError(f"主体 {main_count:,} 面，实际输出 {result.n_cells:,} 面，偏离目标比例")
    target.parent.mkdir(parents=True, exist_ok=True)
    # 先回读校验，再在同一磁盘上重命名，避免失败或中断留下残缺文件。
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        result.save(temp, recompute_normals=False)
        saved = pv.read(temp)
        if (saved.n_points, saved.n_cells) != (result.n_points, result.n_cells):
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
    parser.add_argument("patients", nargs="*", help="病例编号或目录名，如 001 007 或 patient_001，默认全部")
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

    print(f"输入 {INPUT}  输出 {OUTPUT}  人脸主体保留 {KEEP_PERCENT}%")
    done = skipped = 0
    failed = []
    for i, name in enumerate(names, 1):
        source = folders[name] / "face.stl"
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
