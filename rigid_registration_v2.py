"""V2：正中矢状面软约束 + 分区左右平衡的双向刚性 ICP（LPS，mm）。

默认只做 001 002 003 007 027，参考 019 的原始坐标。另传编号可追加病例，
或用 --all 处理输入目录中除参考病例外的所有三位编号患者。
示例：python -B rigid_registration_v2.py --dry-run
      python -B rigid_registration_v2.py 001 002
      python -B rigid_registration_v2.py --all
需要 NumPy、SciPy 及同目录的 rigid_registration.py。只复用 V1 的读写和
粗配准函数，不读取或覆盖 V1 的输出。保存的 T 将原始点映射到 019。
反射只用于估计对称面。最终变换只有旋转、平移，脸不参与估计或选优。
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import rigid_registration as v1

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "meshdata_simplify"
OUTPUT = ROOT / "meshdata_aligned_v2"
INFO = ROOT / "registration_info_v2"
REFERENCE = "patient_019"
PILOT = ("001", "002", "003", "007", "027")
# 下面的解剖分区按 019 的头骨局部坐标（v1.region().center 为原点）定义。
# 阈值是当前简化网格的工程参数。更换裁剪流程或参考骨后需重新核实。
LABELS = ("forehead", "midline", "orbit_R", "orbit_L", "cheek_R", "cheek_L")
BUDGETS = np.array([.22, .18, .20, .20, .10, .10])
PRIOR = .18  # 约束相对于中面对齐初值的额外刚体变化，降低俯仰漂移
PLANE_WEIGHT = 1.5
PLANE_RADIUS = 70.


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
    normal, area = v1.normals_area(v)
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
    reg = v1.region(records, REFERENCE)
    center = rigid(np.eye(3), -reg.center)
    return reg, Bone(records, center, 121), center


def register(records, name, reference_data):
    ref_region, ref, center = reference_data
    reg = v1.region(records, name)
    initial, metrics = v1.register(reg, ref_region)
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
    residual = v1.distances(reg, ref_region, R, move(reg.center, T) - ref_region.center)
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

def existing(ref_hash):
    """只从 V2 目录加载，允许后续追加不同编号，不覆盖已有网格。"""
    folders = {p.name for p in OUTPUT.glob("patient_*") if p.is_dir()}
    matrices, rows = {}, {}
    archive = INFO / "transforms.npz"
    report = INFO / "registration_metrics.csv"
    if archive.exists() or report.exists():
        with np.load(archive, allow_pickle=False) as data:
            matrices = {k: data[k] for k in data.files}
        with report.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["reference_sha256"] != ref_hash or row["reference"] != REFERENCE:
                    raise ValueError("V2 参考头骨不一致")
                rows[row["patient_id"]] = row
    if folders != set(matrices) or folders != set(rows):
        raise ValueError("V2 的 STL、矩阵和汇总信息不一致，请核查")
    for name in folders:
        if not all((OUTPUT / name / f).is_file() for f in v1.FILES):
            raise ValueError(f"{name} 已有 V2 网格不完整")
    return matrices, rows


def run(names, dry_run=False):
    if REFERENCE in names:
        raise ValueError(f"{REFERENCE} 为固定参考，无需重复配准")
    for folder in (OUTPUT, INFO):
        if folder.resolve() != folder:
            raise ValueError(f"不允许重定向输出目录 {folder}")
    ref_file = SOURCE / REFERENCE / "skull.stl"
    digest = hashlib.sha256(ref_file.read_bytes()).hexdigest()
    matrices, rows = existing(digest)
    pending = [name for name in names if dry_run or name not in rows]
    if not pending:
        print("指定病例已有 V2 结果，跳过。")
        return
    for name in pending:
        for file in v1.FILES:
            if not (SOURCE / name / file).is_file():
                raise FileNotFoundError(SOURCE / name / file)

    ref_data = prepare_reference(v1.read_stl(ref_file))
    print(f"V2 参考 {REFERENCE}，LPS mm，共 {len(pending)} 例", flush=True)

    def process(stage):
        for name in pending:
            skull = v1.read_stl(SOURCE / name / "skull.stl")
            T, row = register(skull, name, ref_data)
            face = v1.read_stl(SOURCE / name / "face.stl")
            if stage is not None:
                (stage / name).mkdir()
            for file, records in zip(v1.FILES, (skull, face), strict=True):
                v1.transform_stl(records, T, None if stage is None else stage / name / file)
            matrices[name] = T
            rows[name] = dict(patient_id=name, reference=REFERENCE, **row, reference_sha256=digest)
            print(f"{name} 中线 {row['v1_midline_mm']:+.3f} -> {row['midline_mm']:+.3f} mm，"
                  f"采样均距 {row['v1_mean_mm']:.3f} -> {row['mean_distance_mm']:.3f} mm，"
                  f"{row['reasons'] or 'OK'}", flush=True)

    if dry_run:
        process(None)
        return
    OUTPUT.mkdir(exist_ok=True)
    INFO.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT, prefix=".rigid-v2-") as temp:
        stage = Path(temp)
        process(stage)
        v1.write_summary(stage, matrices, rows)
        for name in pending:
            (stage / name).rename(OUTPUT / name)
        for file in ("transforms.npz", "registration_metrics.csv"):
            (stage / file).replace(INFO / file)
    print(f"网格 {OUTPUT}，矩阵及汇总 {INFO}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patients", nargs="*", help="编号列表，默认只处理五例")
    parser.add_argument("--all", action="store_true", help="处理所有三位编号患者（排除参考病例和测试目录）")
    parser.add_argument("--dry-run", action="store_true", help="在内存中计算和检查，不写结果")
    args = parser.parse_args()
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
            names = list(dict.fromkeys(v1.patient_name(s) for s in (args.patients or PILOT)))
        run(names, args.dry_run)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"V2 配准失败: {exc}\n")
