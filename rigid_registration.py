"""将简化的二进制 STL 刚性配准到 patient_019 的原始 LPS 毫米空间。

python -B rigid_registration.py                   # 默认仅 001、002、003、007、027
python -B rigid_registration.py 004 patient_005   # 仅追加指定病例
python -B rigid_registration.py --dry-run         # 计算、检查，但不落盘

输入为 ../meshdata_simplify，始终只读。每例的 face 和 skull 共用 T。
transforms.npz 按 patient_XXX 索引，列向量约定 p_ref = R @ p_src + t。
CSV 的距离为配准区域独立采样点之间的双向统计，不能当作标志点误差。
依赖 Python 3.10+、NumPy、SciPy。无需 GPU 或手动选点。
"""
import argparse
import csv
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "meshdata_simplify"
OUTPUT = ROOT / "meshdata_aligned"
INFO = ROOT / "registration_info"
REFERENCE = "patient_019"
PILOT = ("001", "002", "003", "007", "027")
FILES = ("skull.stl", "face.stl")
# 源采样数、截断距离(mm)、Huber 阈值(mm)、迭代上限
LEVELS = ((1700, 15., 3., 20), (4000, 9., 2., 20), (8000, 6., 1.5, 60))
STARTS = ((0, 0, 0), (8, -6, 6), (-8, 6, -6))
STL = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def patient_name(value):
    m = re.fullmatch(r"(?:patient_)?([0-9]{1,3}|test)", value)
    if not m:
        raise ValueError(f"无效患者编号 {value!r}")
    return "patient_" + m[1].zfill(3)


def read_stl(path):
    """保留原三角面顺序及绕向，不做去重、重采样、补洞或简化。"""
    size = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(84)
        count = int.from_bytes(header[80:84], "little")
        if not count or size != 84 + count * STL.itemsize:
            raise ValueError(f"非有效二进制 STL: {path}")
        triangles = np.fromfile(f, STL, count=count)
    if len(triangles) != count or not np.isfinite(triangles["v"]).all():
        raise ValueError(f"STL 坐标或面数异常: {path}")
    return triangles


def normals_area(v):
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    size = np.linalg.norm(cross, axis=1)
    if np.any(size == 0):
        raise ValueError("检测到退化三角面，请检查输入及 STL 浮点精度")
    return cross / size[:, None], size / 2


def transform_stl(records, T, dest):
    """对全部三角形应用一次 T。dest=None 时仅做内存检查。"""
    xyz = records["v"].astype(np.float64)
    moved = xyz @ T[:3, :3].T + T[:3, 3]
    result = records.copy()
    result["v"] = moved
    result["normal"], _ = normals_area(result["v"].astype(np.float64))
    if dest is not None:
        with dest.open("xb") as f:
            f.write(b"Rigid registration to patient_019. SPACE=LPS".ljust(80, b"\0"))
            f.write(len(result).to_bytes(4, "little"))
            result.tofile(f)
        result = read_stl(dest)
    if len(result) != len(records) or not np.allclose(result["v"], moved, rtol=0, atol=1e-4):
        raise ValueError(f"STL 变换核验失败: {dest}")


@dataclass
class Region:
    center: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    tree: cKDTree
    check: np.ndarray
    check_tree: cKDTree


def region(records, name):
    """保留颅骨中上部，避开后方人工裁面。此筛选只用于求解与评价。"""
    v = records["v"].astype(np.float64)
    lo, hi = v.min(axis=(0, 1)), v.max(axis=(0, 1))
    if np.any(hi <= lo):
        raise ValueError(f"{name} 骨网格尺寸异常")
    center = (lo + hi) / 2
    center[1] = lo[1] + 40.
    mid = v.mean(axis=1)
    z = (mid[:, 2] - lo[2]) / (hi[2] - lo[2])
    sel = (z > .36) & (z < .75) & (mid[:, 1] < hi[1] - 12.)
    v = v[sel] - center
    if len(v) < 500:
        raise ValueError(f"{name} 可用区域太小，请核对 LPS 方向及毫米单位")
    normals, area = normals_area(v)
    seed = int(name[-3:]) if name[-3:].isdigit() else 1000
    rng = np.random.default_rng(2901 + seed)
    ids = rng.choice(len(v), 28000, p=area / area.sum())
    w = rng.dirichlet([1., 1., 1.], size=len(ids))
    p = np.sum(v[ids] * w[:, :, None], axis=1)
    fit, check = p[:10000], p[10000:]
    return Region(center, fit, normals[ids[:10000]], cKDTree(fit), check, cKDTree(check))


def icp(src, ref, angles):
    """中心化局部坐标中的多阶段点到平面 ICP，增量旋转左乘。"""
    R = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    d = np.zeros(3)
    for count, limit, huber, iterations in LEVELS:
        converged = False
        for _ in range(iterations):
            p = src.points[:count] @ R.T + d
            dist, ids = ref.tree.query(p)
            n = ref.normals[ids]
            good = (dist < limit) & (np.sum((src.normals[:count] @ R.T) * n, axis=1) > .5)
            if good.sum() < max(80, count // 10):
                raise ValueError("骨面有效对应过少，请检查朝向、裁剪及法向")
            x, y, n = p[good], ref.points[ids[good]], n[good]
            r = np.sum(n * (x - y), axis=1)
            weights = np.minimum(1., huber / np.maximum(np.abs(r), 1e-10))
            J = np.column_stack((np.cross(x, n), n))
            A = J.T * weights
            step = np.linalg.solve(A @ J + np.eye(6) * 1e-9, -A @ r)
            delta = Rotation.from_rotvec(step[:3]).as_matrix()
            R, d = delta @ R, delta @ d + step[3:]
            if 75 * np.linalg.norm(step[:3]) + np.linalg.norm(step[3:]) < .012:
                converged = True
                break
    return R, d, converged


def distances(src, ref, R, d):
    forward = ref.check_tree.query(src.check @ R.T + d)[0]
    backward = src.check_tree.query((ref.check - d) @ R)[0]
    return np.concatenate((forward, backward))


def rms_difference(points, R, d, other_R, other_d):
    offset = points @ (R - other_R).T + d - other_d
    return float(np.sqrt(np.mean(np.sum(offset ** 2, axis=1))))


def register(src, ref):
    """只接受两个头骨的骨面数据。选取双向截断平均距离最小的初值。"""
    before = distances(src, ref, np.eye(3), np.zeros(3))
    trials = []
    for angles in STARTS:
        try:
            R, d, converged = icp(src, ref, angles)
        except (ValueError, np.linalg.LinAlgError):
            continue
        residual = distances(src, ref, R, d)
        trials.append((np.minimum(residual, 10.).mean(), R, d, converged, residual))
    if not trials:
        raise ValueError("所有 ICP 初值均失败")
    _, R, d, converged, residual = min(trials, key=lambda item: item[0])
    spread = max(rms_difference(src.check, R, d, t[1], t[2]) for t in trials)
    # 反向配准仅作独立质检，不使用人脸或额外参考病例。
    rev_R, rev_d, rev_ok = icp(ref, src, STARTS[0])
    reverse = rms_difference(src.check, R, d, rev_R.T, -rev_R.T @ rev_d)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = ref.center + d - R @ src.center
    if (not np.isfinite(T).all() or np.linalg.norm(R.T @ R - np.eye(3)) > 1e-8
            or abs(np.linalg.det(R) - 1) > 1e-8):
        raise ValueError("求解结果不是刚体变换")

    angle = np.degrees(Rotation.from_matrix(R).magnitude())
    coverage = np.mean(residual < 5.)
    # 仅为这批数据的人工复核提示，不能解释为临床精度或解剖正确性。
    checks = [
        (not converged, "iteration_limit"),
        (not rev_ok, "reverse_iteration_limit"),
        (len(trials) < len(STARTS), "incomplete_starts"),
        (coverage < .85, "low_coverage"),
        (angle > 15., "large_rotation"),
        (spread > 2., "unstable_starts"),
        (reverse > 2., "reverse_disagreement"),
        (residual.mean() >= before.mean(), "no_improvement"),
    ]
    flags = [label for flag, label in checks if flag]
    metrics = dict(
        rotation_angle_deg=round(angle, 5),
        initial_mean_mm=round(before.mean(), 5),
        mean_distance_mm=round(residual.mean(), 5),
        p95_distance_mm=round(np.percentile(residual, 95), 5),
        coverage_5mm=round(coverage, 6),
        multistart_rms_mm=round(spread, 5),
        reverse_rms_mm=round(reverse, 5),
        converged=bool(converged), needs_review=bool(flags), reasons="|".join(flags),
    )
    return T, metrics

def load_existing(ref_hash):
    """仅允许向相同参考骨的完整结果追加新病例，不覆盖已有 STL。"""
    npz_path = INFO / "transforms.npz"
    csv_path = INFO / "registration_metrics.csv"
    transforms, rows = {}, {}
    if npz_path.exists() or csv_path.exists():
        with np.load(npz_path, allow_pickle=False) as archive:
            transforms = {name: archive[name] for name in archive.files}
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["reference"] != REFERENCE or row["reference_sha256"] != ref_hash:
                    raise ValueError("参考头骨与已有结果不一致，拒绝混合坐标系")
                rows[row["patient_id"]] = row
    folders = {p.name for p in OUTPUT.glob("patient_*") if p.is_dir()}
    if folders != set(rows) or folders != set(transforms):
        raise ValueError("已有输出目录、CSV 和 NPZ 病例不一致，请先核对")
    for name in folders:
        if not all((OUTPUT / name / file).is_file() for file in FILES):
            raise ValueError(f"{name} 的已有输出不完整")
    return transforms, rows


def write_summary(stage, transforms, rows):
    with (stage / "transforms.npz").open("xb") as f:
        np.savez(f, **transforms)
    with (stage / "registration_metrics.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[name] for name in sorted(rows))


def run(names, dry_run):
    if REFERENCE in names:
        raise ValueError(f"{REFERENCE} 已在参考空间内，不作为待配准病例")
    for directory in (OUTPUT, INFO):
        if directory.resolve() != directory:
            raise ValueError(f"不允许重定向输出目录: {directory}")
    ref_file = SOURCE / REFERENCE / "skull.stl"
    ref_hash = hashlib.sha256(ref_file.read_bytes()).hexdigest()
    transforms, rows = load_existing(ref_hash)
    pending = []
    for name in names:
        if name in rows and not dry_run:
            print(f"{name} 已处理，跳过")
            continue
        for file in FILES:
            if not (SOURCE / name / file).is_file():
                raise FileNotFoundError(SOURCE / name / file)
        pending.append(name)
    if not pending:
        return

    print(f"参考 {REFERENCE}，LPS mm，病例 {', '.join(pending)}", flush=True)
    ref = region(read_stl(ref_file), REFERENCE)

    def process(stage=None):
        for name in pending:
            folder = SOURCE / name
            skull = read_stl(folder / "skull.stl")
            T, metrics = register(region(skull, name), ref)
            face = read_stl(folder / "face.stl")
            if stage is not None:
                (stage / name).mkdir()
            for filename, records in zip(FILES, (skull, face), strict=True):
                transform_stl(records, T, None if stage is None else stage / name / filename)
            transforms[name] = T
            rows[name] = dict(patient_id=name, reference=REFERENCE, **metrics,
                              reference_sha256=ref_hash)
            print(f"{name}  {metrics['initial_mean_mm']:.3f} -> "
                  f"{metrics['mean_distance_mm']:.3f} mm，"
                  f"5 mm 覆盖率 {metrics['coverage_5mm']:.1%}，"
                  f"旋转 {metrics['rotation_angle_deg']:.2f}°  "
                  f"{metrics['reasons'] or 'OK'}", flush=True)

    if dry_run:
        process()
        return
    # 所有病例均通过几何检查和 STL 回读后才发布，临时目录在输出区内。
    OUTPUT.mkdir(exist_ok=True)
    INFO.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT, prefix=".rigid-") as tmp:
        stage = Path(tmp)
        process(stage)
        write_summary(stage, transforms, rows)
        for name in pending:
            (stage / name).rename(OUTPUT / name)
        for file in ("transforms.npz", "registration_metrics.csv"):
            (stage / file).replace(INFO / file)
    print(f"已完成 {len(pending)} 例。网格 {OUTPUT}，汇总 {INFO}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patients", nargs="*", help="如 001 002 或 patient_003，默认仅运行五例")
    parser.add_argument("--dry-run", action="store_true", help="只在内存中计算和检查")
    args = parser.parse_args()
    try:
        names = list(dict.fromkeys(patient_name(p) for p in (args.patients or PILOT)))
        run(names, args.dry_run)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"刚性配准失败: {exc}\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
