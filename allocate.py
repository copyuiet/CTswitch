"""头骨刚性配准 V2（LPS，mm），独立运行需要 Python 3.10+、NumPy 和 SciPy。

python -B allocate.py                默认处理 001、002、003、007、027
python -B allocate.py 001 027        指定病例，跳过已有完整结果
python -B allocate.py --all          处理全部三位编号病例，排除参考骨和测试目录
python -B allocate.py 001 002 003 --dry-run  从简化头骨重新配准，不读历史矩阵，不写文件

以 patient_019 为参考，从头骨估计变换，同一矩阵同步应用于头骨和人脸。
先进行多初值点到面 ICP，再用正中矢状面软约束与左右分区平衡做双向细配准。
反射仅用于估计对称面。最终变换只有旋转和平移，p_ref = R @ p_src + t。
输入 meshdata_simplify 只读。新结果默认保存到 meshdata_aligned_v2，
矩阵与指标保存到 registration_info_v2，也兼容已归档到 meshdata_aligned 的 V2 网格。
有汇总记录但整个网格目录缺失时，默认运行和 --all 保留缺失状态。显式指定该编号
才会重算并与存档核对，匹配后只写该例的两份 STL。两份网格均使用当次求解的矩阵。
--dry-run 对所有选中病例重新求解，包括已有结果的病例，跳过历史汇总检查。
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
OUTPUT = ROOT / "meshdata_aligned_v2"
INFO = ROOT / "registration_info_v2"
# 仅在原 V2 网格目录缺失、V2 汇总齐全且没有旧版汇总目录时尝试归档路径。
# existing() 仍须校验参考骨、患者编号和每例的两份 STL，失败时停止。
ARCHIVE = ROOT / "meshdata_aligned"
if (not OUTPUT.exists() and ARCHIVE.is_dir() and not (ROOT / "registration_info").exists()
        and (INFO / "transforms.npz").is_file() and (INFO / "registration_metrics.csv").is_file()):
    OUTPUT = ARCHIVE

REFERENCE = "patient_019"
PILOT = ("001", "002", "003", "007", "027")
FILES = ("skull.stl", "face.stl")
# 源采样数、截断距离(mm)、Huber 阈值(mm)、迭代上限
LEVELS = ((1700, 15., 3., 20), (4000, 9., 2., 20), (8000, 6., 1.5, 60))
STARTS = ((0, 0, 0), (8, -6, 6), (-8, 6, -6))
STL = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])

# 下面的解剖分区按 019 的头骨局部坐标（region().center 为原点）定义。
# 阈值是当前简化网格的工程参数。更换裁剪流程或参考骨后需重新核实。
LABELS = ("forehead", "midline", "orbit_R", "orbit_L", "cheek_R", "cheek_L")
BUDGETS = np.array([.22, .18, .20, .20, .10, .10])
PRIOR = .18  # 约束相对于中面对齐初值的额外刚体变化，降低俯仰漂移
PLANE_WEIGHT = 1.5
PLANE_RADIUS = 70.


def patient_name(value):
    # PowerShell 补全目录名时可能在编号末尾加一个分隔符。
    m = re.fullmatch(r"(?:patient_)?([0-9]{1,3}|test)[/\\]?", value)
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


def coarse_register(src, ref):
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


def rigid(R, t):
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = R, t
    return A


def move(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def rotangle(R):
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def surface_samples(records, initial, seed):
    """从完整网格按面积抽样，后裁面在原始坐标中识别。"""
    v = records["v"].astype(float)
    v = v[v[:, :, 1].mean(1) < v[:, :, 1].max() - 8.]
    v = move(v, initial)
    normal, area = normals_area(v)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(v), 120000, p=area / area.sum())
    w = rng.dirichlet([1., 1., 1.], len(idx))
    points = (v[idx] * w[:, :, None]).sum(1)
    return points, normal[idx]


def estimate_plane(points, normals):
    """最小化骨面与自身镜像的鲁棒点面距离。平面 n·p=b，n 指向 LPS +X。"""
    keep = (points[:, 2] > -51) & (points[:, 2] < 68) & (points[:, 1] < 42)
    p, m = points[keep], normals[keep]
    if len(p) < 5000:
        raise ValueError("估计对称面时可用点不足")
    tree = cKDTree(p)

    def fit(offset):
        n = np.array([1., 0., 0.])
        b = offset
        for count, limit, huber, it in ((3500, 16., 3., 20), (16000, 8., 1.7, 28)):
            x, a = p[:count], m[:count]
            for _ in range(it):
                signed = x @ n - b
                mirror = x - 2 * signed[:, None] * n
                reflected_n = a - 2 * (a @ n)[:, None] * n
                dist, ids = tree.query(mirror)
                y, u = p[ids], m[ids]
                ok = (dist < limit) & ((reflected_n * u).sum(1) > .5)
                if ok.mean() < .25:
                    raise ValueError("镜像对应不足，请核查头骨覆盖与方向")
                r = (u * (mirror - y)).sum(1)[ok]
                w = np.minimum(1., huber / np.maximum(np.abs(r), 1e-9))
                # n_x=sqrt(1-n_y²-n_z²)，未知量为 n_y、n_z、b。
                g = (u @ n)[:, None] * x + signed[:, None] * u
                J = -2 * np.column_stack((g[:, 1:] - g[:, :1] * (n[1:] / n[0]), -u @ n))[ok]
                diff = np.linalg.solve((J.T * w) @ J, -(J.T @ (w * r)))
                n[1:] += diff[:2]
                if n[1:] @ n[1:] > .25:
                    raise ValueError("初配准后对称面方向异常")
                n[0] = np.sqrt(1 - n[1:] @ n[1:])
                b += diff[2]
                if 60 * np.linalg.norm(diff[:2]) + abs(diff[2]) < .002:
                    break
        return n, b

    # 由两侧及中央三个初值拟合，取接近中位结果的候选，记录分歧。
    fits = [fit(x) for x in (0., -5., 5.)]
    vec = np.array([np.r_[PLANE_RADIUS * n, b] for n, b in fits])
    dev = np.linalg.norm(vec - np.median(vec, axis=0), axis=1)
    return fits[np.argmin(dev)], float(dev.max())


def plane_transform(plane, T):
    n, b = plane
    n = T[:3, :3] @ n
    return n, b + n @ T[:3, 3]


def plane_coordinates(plane):
    n, b = plane
    # 在参考鼻眶中央附近的固定 Y、Z 上测量横向位置。
    return np.array([(b + 8 * n[1] + 7 * n[2]) / n[0],
                     np.degrees(np.arctan2(n[1], n[0])), -np.degrees(np.arcsin(n[2]))])


def plane_support(plane):
    n, b = plane
    u = np.cross(n, [0., 0., 1.])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return b * n + PLANE_RADIUS * np.array([u, -u, v, -v])


def split_regions(p, plane):
    """0 额部、1 中线、2/3 右/左眶周、4/5 右/左颧区，-1 不参与。"""
    n, b = plane
    x, y, z = p @ n - b, p[:, 1], p[:, 2]
    group = np.full(len(p), -1, dtype=int)
    face = (np.abs(x) < 64) & (y < 21)
    group[face & (z > 20) & (z < 56) & (y < 8)] = 0
    group[face & (z > -21) & (z <= 20) & (np.abs(x) < 12) & (y < -8)] = 1
    for side, j in ((-1, 2), (1, 3)):
        group[face & (z > -17) & (z <= 20) & (side*x >= 12) & (side*x < 56)] = j
        group[face & (z > -36) & (z <= -17) & (side*x > 27) & (y < 11)] = j + 2
    return group


class Bone:
    """初始对齐后，在共同局部坐标中建立匹配所需表面和查询点。"""
    def __init__(self, records, initial, seed):
        p, m = surface_samples(records, initial, seed)
        self.plane, self.stability = estimate_plane(p, m)
        self.points, self.normals, self.tree = p, m, cKDTree(p)
        groups = split_regions(p, self.plane)
        # 按区均匀取样，避免由面积或原网格顶点密度决定权重。
        self.ids = np.concatenate([np.flatnonzero(groups == j)[:1700] for j in range(6)])
        self.groups = groups[self.ids]
        self.count = np.bincount(self.groups, minlength=6)
        if np.min(self.count[:4]) < 80:
            raise ValueError("眶鼻或额部有效面积太小，不能可靠地进行分区配准")


def pairs(src, dst, A, limit, huber, reverse=False):
    """返回正向或反向对应在同一增量坐标下的法方程及分区覆盖率。"""
    R, t = A[:3, :3], A[:3, 3]
    p, a = src.points[src.ids], src.normals[src.ids]
    if reverse:
        dist, ids = dst.tree.query((p - t) @ R)
        n = dst.normals[ids] @ R.T
        dot = (n * a).sum(1)
        r = ((move(dst.points[ids], A) - p) * n).sum(1)
        x = p  # 反向时平面也在旋转，故旋转导数使用固定参考点
    else:
        x = move(p, A)
        dist, ids = dst.tree.query(x)
        n = dst.normals[ids]
        dot = (n * (a @ R.T)).sum(1)
        r = ((x - dst.points[ids]) * n).sum(1)
    ok = (dist < limit) & (dot > .5)
    good = np.bincount(src.groups[ok], minlength=6)
    coverage = good / np.maximum(src.count, 1)
    if ok.sum() < 500:
        raise ValueError("分区配准有效对应不足")
    w = ok * np.minimum(1., huber / np.maximum(np.abs(r), 1e-8))
    mass = np.bincount(src.groups, weights=w, minlength=6)
    # 配对区域共享相同权重预算，低覆盖和极少量匹配不能被过度放大。
    reliability = np.minimum(1., coverage / .4) * np.minimum(1., good / 120.)
    w *= (BUDGETS * reliability / np.maximum(mass, 1.))[src.groups]
    J = np.column_stack((np.cross(x, n), n))
    return (J.T * w) @ J, J.T @ (w*r), coverage


def refine(src, ref):
    """将两中面初步对齐，再用双向几何与平面上四个虚拟锚点联合约束 6 自由度。"""
    n0, b0 = ref.plane
    n, b = src.plane
    A = rigid(Rotation.align_vectors(n0, n)[0].as_matrix(), (b0-b)*n0)
    support = plane_support(src.plane)
    controls = np.vstack((np.eye(3), -np.eye(3))) * 70
    prior = move(controls, A)
    # 三初值不一致时减弱对称先验，并在结果中标记。
    strength = PLANE_WEIGHT / max(1., src.stability, ref.stability)
    for limit, huber, iterations in ((10., 2.5, 18), (7., 1.7, 32)):
        converged = False
        for _ in range(iterations):
            L, g, _ = pairs(src, ref, A, limit, huber)
            M, h, _ = pairs(ref, src, A, limit, huber, True)
            anchors = move(support, A)
            J = np.column_stack((np.cross(anchors, n0), np.tile(n0, (len(anchors), 1))))
            r = anchors @ n0 - b0
            lhs = (L+M)/2 + strength * J.T @ J / len(r)
            rhs = (g+h)/2 + strength * J.T @ r / len(r)
            # 中面不决定俯仰和面内平移。弱先验抑制它们过度偏离初配准。
            for q, target in zip(move(controls, A), prior):
                B = np.column_stack((np.cross(q, np.eye(3)), np.eye(3)))
                lhs += PRIOR * (B.T @ B) / 6
                rhs += PRIOR * (B.T @ (q-target)) / 6
            delta = np.linalg.solve(lhs + 1e-10*np.eye(6), -rhs)
            A = rigid(Rotation.from_rotvec(delta[:3]).as_matrix(), delta[3:]) @ A
            if 70 * np.linalg.norm(delta[:3]) + np.linalg.norm(delta[3:]) < .01:
                converged = True
                break
    cover = .5 * (pairs(src, ref, A, 6., 1.5)[2] + pairs(ref, src, A, 6., 1.5, True)[2])
    return A, converged, cover


def prepare_reference(records):
    reg = region(records, REFERENCE)
    center = rigid(np.eye(3), -reg.center)
    return reg, Bone(records, center, 121), center


def register(records, name, reference_data):
    ref_region, ref, center = reference_data
    reg = region(records, name)
    initial, metrics = coarse_register(reg, ref_region)
    seed = 102 + (int(name[-3:]) if name[-3:].isdigit() else 1000)
    src = Bone(records, center @ initial, seed)
    A, ok, cover = refine(src, ref)
    # 修正量 A 只在参考骨中心化坐标中定义，须先撤销中心平移。
    T = np.linalg.inv(center) @ A @ center @ initial
    R = T[:3, :3]
    if (not np.isfinite(T).all() or abs(np.linalg.det(R) - 1) > 1e-8
            or np.linalg.norm(R.T @ R - np.eye(3)) > 1e-8):
        raise ValueError("V2 未得到有效刚体变换")

    # 与 V1 使用同一组独立采样点和原有裁剪区域，保证 CSV 列可比。
    residual = distances(reg, ref_region, R, move(reg.center, T) - ref_region.center)
    before = plane_coordinates(src.plane) - plane_coordinates(ref.plane)
    after = plane_coordinates(plane_transform(src.plane, A)) - plane_coordinates(ref.plane)
    instability = max(src.stability, ref.stability)
    flags = []
    for condition, reason in [
        (not ok, "iteration_limit"), (instability > 1., "plane_unstable"),
        (abs(after[0]) > 1.5 or np.max(np.abs(after[1:])) > 1.5, "midplane_residual"),
        (np.min(cover[2:4]) < .5 or abs(cover[2]-cover[3]) > .2, "orbit_coverage"),
        (np.mean(residual < 5.) < .85, "low_coverage"),
        (rotangle(R) > 15., "large_rotation"),
        (residual.mean() > metrics["mean_distance_mm"] + .3, "check_region_score"),
    ]:
        if condition:
            flags.append(reason)
    row = dict(
        rotation_angle_deg=rotangle(R), initial_mean_mm=metrics["initial_mean_mm"],
        mean_distance_mm=residual.mean(), p95_distance_mm=np.percentile(residual, 95),
        coverage_5mm=np.mean(residual < 5.), converged=ok,
        needs_review=bool(flags), reasons="|".join(flags),
        v1_mean_mm=metrics["mean_distance_mm"], v1_p95_mm=metrics["p95_distance_mm"],
        v1_coverage_5mm=metrics["coverage_5mm"], correction_deg=rotangle(A[:3, :3]),
        plane_spread_mm=instability, v1_midline_mm=before[0], midline_mm=after[0],
        v1_yaw_deg=before[1], yaw_deg=after[1], v1_roll_deg=before[2], roll_deg=after[2],
    )
    row.update({label + "_match": val for label, val in zip(LABELS, cover)})
    return T, {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k,v in row.items()}


def write_summary(stage, transforms, rows):
    with (stage / "transforms.npz").open("xb") as f:
        np.savez(f, **transforms)
    with (stage / "registration_metrics.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[name] for name in sorted(rows))


def existing(ref_hash):
    """校验 V2 网格、变换和质检表的一致性，保留已有病例。"""
    folders = {p.name for p in OUTPUT.glob("patient_*") if p.is_dir()}
    matrices, rows = {}, {}
    archive = INFO / "transforms.npz"
    report = INFO / "registration_metrics.csv"
    if archive.is_file() != report.is_file():
        raise ValueError(f"{INFO} 中 transforms.npz 与 registration_metrics.csv 必须同时存在")
    if archive.exists() or report.exists():
        with np.load(archive, allow_pickle=False) as data:
            matrices = {k: data[k] for k in data.files}
        with report.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["reference_sha256"] != ref_hash or row["reference"] != REFERENCE:
                    raise ValueError("V2 参考头骨不一致")
                name = row["patient_id"]
                if name in rows:
                    raise ValueError(f"CSV 中有重复病例 {name}")
                rows[name] = row
    if matrices.keys() != rows.keys():
        raise ValueError(f"V2 矩阵与 CSV 的病例编号不一致：{sorted(matrices.keys() ^ rows.keys())}")
    extra = folders - rows.keys()
    if extra:
        raise ValueError(f"以下网格目录缺少 V2 矩阵和 CSV 记录：{sorted(extra)}")
    for name in folders:
        absent = [f for f in FILES if not (OUTPUT / name / f).is_file()]
        if absent:
            raise ValueError(f"{OUTPUT / name} 缺少 {', '.join(absent)}，已停止以保护现有文件")
    return matrices, rows, rows.keys() - folders


def verify_recalculation(name, T, metrics, saved_T, saved_row):
    """只有重算结果与已保存的 V2 记录一致时，才允许重新生成缺失目录。"""
    if saved_T.shape != (4, 4) or not np.allclose(saved_T, T, rtol=0, atol=1e-8):
        raise ValueError(f"{name} 重算矩阵与存档不一致，未写入网格")
    for key, value in metrics.items():
        saved = saved_row[key]
        if isinstance(value, float):
            matches = np.isclose(value, float(saved), rtol=0, atol=1e-6)
        else:
            matches = str(value) == saved
        if not matches:
            raise ValueError(f"{name} 重算指标 {key} 与存档不一致，未写入网格")


def run(names, dry_run=False, *, rebuild_missing=True):
    if REFERENCE in names:
        raise ValueError(f"{REFERENCE} 为固定参考，无需重复配准")
    ref_file = SOURCE / REFERENCE / "skull.stl"
    if dry_run:
        # 独立测试路径：所有输入都来自简化网格，历史记录不参与选择或求解。
        print("只读测试：从头骨重新计算配准矩阵，不读取历史矩阵或汇总，不写文件。")
        pending = list(names)
        missing = set()
    else:
        for folder in (OUTPUT, INFO):
            if folder.resolve() != folder:
                raise ValueError(f"不允许重定向输出目录 {folder}")
        digest = hashlib.sha256(ref_file.read_bytes()).hexdigest()
        matrices, rows, missing = existing(digest)
        if OUTPUT == ARCHIVE:
            print(f"使用已归档的 V2 网格 {OUTPUT}")
        if missing:
            print(f"有 V2 记录但网格目录缺失：{', '.join(sorted(missing))}。仅显式指定编号时重新生成。")
        pending = [name for name in names
                   if name not in rows or (rebuild_missing and name in missing)]
        if not pending:
            print("指定病例已有 V2 记录，跳过。可加 --dry-run 重新计算并检查，不写文件。")
            return
    for name in pending:
        for file in FILES:
            if not (SOURCE / name / file).is_file():
                raise FileNotFoundError(SOURCE / name / file)

    ref_data = prepare_reference(read_stl(ref_file))
    print(f"V2 参考 {REFERENCE}，LPS mm，共 {len(pending)} 例", flush=True)

    def process(stage):
        for name in pending:
            skull = read_stl(SOURCE / name / "skull.stl")
            T, row = register(skull, name, ref_data)
            if name in missing:
                verify_recalculation(name, T, row, matrices[name], rows[name])
            face = read_stl(SOURCE / name / "face.stl")
            if stage is not None:
                (stage / name).mkdir()
            for file, records in zip(FILES, (skull, face), strict=True):
                transform_stl(records, T, None if stage is None else stage / name / file)
            if stage is not None and name not in rows:
                matrices[name] = T
                rows[name] = dict(patient_id=name, reference=REFERENCE, **row, reference_sha256=digest)
            print(f"{name} 中线 {row['v1_midline_mm']:+.3f} -> {row['midline_mm']:+.3f} mm，"
                  f"采样均距 {row['v1_mean_mm']:.3f} -> {row['mean_distance_mm']:.3f} mm，"
                  f"{row['reasons'] or 'OK'}", flush=True)

    if dry_run:
        process(None)
        return
    update_summary = any(name not in rows for name in pending)
    OUTPUT.mkdir(exist_ok=True)
    INFO.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT, prefix=".rigid-v2-") as temp:
        stage = Path(temp)
        process(stage)
        if update_summary:
            write_summary(stage, matrices, rows)
        for name in pending:
            if (OUTPUT / name).exists():
                raise FileExistsError(f"目标已存在，拒绝覆盖：{OUTPUT / name}")
        for name in pending:
            (stage / name).rename(OUTPUT / name)
        if update_summary:
            for file in ("transforms.npz", "registration_metrics.csv"):
                (stage / file).replace(INFO / file)
    print(f"网格 {OUTPUT}，矩阵及汇总 {INFO}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patients", nargs="*", help="编号列表，默认只处理五例")
    parser.add_argument("--all", action="store_true", help="处理所有三位编号患者（排除参考病例和测试目录）")
    parser.add_argument("--dry-run", action="store_true", help="重新配准所有选中病例，不读取历史矩阵和汇总，不写结果")
    args = parser.parse_args(argv)
    if args.all and args.patients:
        parser.error("--all 不能与指定患者编号同时使用")
    try:
        if args.all:
            names = sorted(
                folder.name for folder in SOURCE.glob("patient_[0-9][0-9][0-9]")
                if folder.is_dir() and folder.name != REFERENCE
            )
            if not names:
                raise ValueError(f"未在 {SOURCE} 找到待配准的编号患者")
        else:
            names = list(dict.fromkeys(patient_name(s) for s in (args.patients or PILOT)))
        run(names, args.dry_run, rebuild_missing=bool(args.patients))
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"V2 配准失败: {exc}\n")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
