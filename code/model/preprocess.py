r"""第一阶段：固定模板拓扑、逐例 DiffusionNet 算子和模板到骨的 KNN。

在项目根目录执行 code\.venv\Scripts\python.exe -B code/model/preprocess.py 001
可指定多个编号。默认验证并复用已有缓存，--check 只读，--rebuild 显式重算。
坐标 vertices、relative_position 使用网络尺度，distances_mm 使用物理毫米。
"""
import argparse
import hashlib
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import torch

if __package__:
    from . import config as cfg
else:
    import config as cfg

sys.path.insert(0, str(cfg.DIFFUSION_SRC))
sys.path.insert(0, str(cfg.ROOT / "code"))
from run_spare import read_mesh
import diffusion_net


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_xyz(mm):
    return ((mm - np.asarray(cfg.ORIGIN_MM)) / cfg.SCALE_MM).astype(np.float32)


def case_name(value):
    match = re.fullmatch(r"(?:patient_)?([0-9]{3})", value)
    if not match:
        raise argparse.ArgumentTypeError("请输入三位编号，例如 001 或 patient_001")
    return "patient_" + match[1]


def load_template():
    with np.load(cfg.TEMPLATE, allow_pickle=False) as a:
        v, f, normals = a["vertices"], a["faces"], a["normals"]
        digest = hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()
        require(digest == cfg.TEMPLATE_HASH == a["template_hash"].item()
                and a["template_id"].item() == cfg.TEMPLATE_ID
                and a["reference_patient"].item() == cfg.REFERENCE
                and a["coordinate_system"].item() == "LPS" and a["unit"].item() == "mm",
                "模板版本、坐标或哈希不匹配")
        require(normals.shape == v.shape and np.allclose(np.linalg.norm(normals, axis=1), 1),
                "模板法向异常")
    return v, f, normals


def check_label(case, v, f):
    # 只做完整性核对。真实脸、位移和拟合坐标不进入骨算子或 KNN。
    with np.load(cfg.LABELS / case / "face.npz", allow_pickle=False) as a:
        for key, expected in (("case_id", case), ("template_id", cfg.TEMPLATE_ID),
                              ("template_hash", cfg.TEMPLATE_HASH), ("reference_patient", cfg.REFERENCE),
                              ("coordinate_system", "LPS"), ("unit", "mm")):
            require(a[key].item() == expected, f"{case} 标签 {key} 不匹配")
        require(np.array_equal(f, a["faces"]), "标签拓扑不匹配")
        r, d = a["vertices"], a["displacement"]
        require(v.shape == r.shape == d.shape and np.max(np.abs(v + d - r)) < 1e-4,
                "标签位移或坐标异常")


def template_topology(faces, n):
    """根据三角面绕向遍历一环，再按父点方向依次扩展。开边界从扇形端点起步。"""
    fans = [{} for _ in range(n)]
    for a, b, c in faces.tolist():
        for v, i, j in ((a, b, c), (b, c, a), (c, a, b)):
            require(i not in fans[v], f"顶点 {v} 处面绕向异常")
            fans[v][i] = j
    rings = []
    for v, fan in enumerate(fans):
        starts = fan.keys() - set(fan.values())
        start = min(starts or fan.keys())
        ring = [start]
        while ring[-1] in fan and fan[ring[-1]] != start:
            u = fan[ring[-1]]
            require(u not in ring, f"顶点 {v} 邻域循环异常")
            ring.append(u)
        require(set(ring) == set(fan) | set(fan.values()), f"顶点 {v} 一环不连通")
        rings.append(ring)

    step = cfg.SPIRAL_DILATION
    count = 1 + (cfg.SPIRAL_LENGTH - 1) * step
    seq = np.empty((n, cfg.SPIRAL_LENGTH), dtype=np.int32)
    for v, ring in enumerate(rings):
        order = [v] + ring
        parent = {u: v for u in ring}
        cursor = 1
        while len(order) < count and cursor < len(order):
            u = order[cursor]
            cursor += 1
            neighbors = rings[u]
            j = neighbors.index(parent[u])
            for w in neighbors[j+1:] + neighbors[:j]:
                if w != v and w not in parent:
                    order.append(w)
                    parent[w] = u
        require(len(order) >= count, f"顶点 {v} 所在连通分量太小")
        seq[v] = order[:count:step]
    edges = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), axis=1)
    return dict(spiral_indices=seq, edges=np.unique(np.sort(edges, axis=1), axis=0))


def bone_mesh(case):
    if case == cfg.REFERENCE:
        folder = cfg.SIMPLIFIED
    else:
        folder = cfg.ALIGNED
        local_transform = folder / case / 'to_019.txt'
        if local_transform.is_file():
            a = np.loadtxt(local_transform)
        else:
            with np.load(cfg.TRANSFORMS, allow_pickle=False) as z:
                a = z[case]
        require(a.shape == (4, 4) and np.isfinite(a).all()
                and np.allclose(a[3], [0, 0, 0, 1])
                and np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
                and np.isclose(np.linalg.det(a[:3, :3]), 1), f"{case} 刚性矩阵异常")
    # 已在参考空间，不再应用变换。点序采用项目统一的 VTK STL 读取方式。
    path = folder / case / "skull.stl"
    mesh, vertices, faces = read_mesh(path)
    v, f = vertices.copy(), faces.astype(np.int32)
    require(len(v) > max(cfg.K_EIG, cfg.KNN_K), "骨顶点不足")
    return v, f, dict(case_id=case, skull_sha256=file_hash(path),
                      mesh_hash=hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest())


def operators(v, f):
    xyz = model_xyz(v)
    # 面积加权法向，使用与扩散切平面相同的法向作输入特征。
    a, b, c = v.astype(np.float64)[f].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    require(np.all(np.linalg.norm(area, axis=1) > 0), "头骨网格有退化面")
    normal = np.zeros_like(v, dtype=np.float64)
    for corner in f.T:
        np.add.at(normal, corner, area)
    lengths = np.linalg.norm(normal, axis=1)
    require(np.all(lengths > 1e-12), "存在无法定义法向的骨顶点")
    normal = (normal / lengths[:, None]).astype(np.float32)
    # 官方算子只计算一次，按 COO 保存，不创建额外的官方缓存。
    _, mass, lap, vals, vecs, gx, gy = diffusion_net.geometry.get_operators(
        torch.from_numpy(xyz), torch.from_numpy(f).long(), k_eig=cfg.K_EIG,
        normals=torch.from_numpy(normal), op_cache_dir=None)
    data = dict(vertices=xyz, faces=f, normals=normal, mass=mass.numpy(),
                evals=vals.numpy(), evecs=vecs.numpy())
    for name, matrix in (("L", lap), ("gradX", gx), ("gradY", gy)):
        coo = matrix.coalesce()
        data[name + "_indices"] = coo.indices().numpy().astype(np.int32)
        data[name + "_values"] = coo.values().numpy()
    return data


def sparse_tensor(data, name):
    """从 operators.npz 重建官方前向接口所需的稀疏 COO 张量。"""
    n = len(data["mass"])
    return torch.sparse_coo_tensor(torch.from_numpy(data[name + "_indices"]).long(),
                                   torch.from_numpy(data[name + "_values"]), (n, n),
                                   check_invariants=True).coalesce()


def mapping(t, s):
    distances, idx = cKDTree(s).query(t, k=cfg.KNN_K)
    w = 1 / (distances + cfg.KNN_EPS_MM)
    w /= w.sum(axis=1, keepdims=True)
    relative = (t - (s[idx] * w[..., None]).sum(axis=1)) / cfg.SCALE_MM
    return dict(knn_indices=idx.astype(np.int32), distances_mm=distances.astype(np.float32),
                knn_weights=w.astype(np.float32), relative_position=relative.astype(np.float32))


def validate_operators(data, s, f):
    n = len(s)
    require(np.array_equal(data["vertices"], model_xyz(s)) and np.array_equal(data["faces"], f),
            "头骨缓存与原网格点序不一致")
    m, e, phi = data["mass"], data["evals"], data["evecs"]
    require(m.shape == (n,) and (m > 0).all(), "顶点质量异常")
    require(data["normals"].shape == s.shape
            and np.allclose(np.linalg.norm(data["normals"], axis=1), 1), "骨法向异常")
    require(e.shape == (cfg.K_EIG,) and phi.shape == (n, cfg.K_EIG)
            and e[0] >= 0 and np.all(np.diff(e) >= 0), "谱数据异常")
    gram = phi.T @ (m[:, None] * phi)
    require(np.max(np.abs(gram - np.eye(cfg.K_EIG))) < 1e-4, "谱基未满足质量正交条件")
    for name in ("L", "gradX", "gradY"):
        ij, val = data[name + "_indices"], data[name + "_values"]
        require(ij.shape == (2, len(val)) and ij.min() >= 0 and ij.max() < n
                and np.any(val), f"{name} 稀疏矩阵异常")


def validate_topology(data, n, faces):
    seq, edges = data["spiral_indices"], data["edges"]
    require(seq.shape == (n, cfg.SPIRAL_LENGTH) and seq.min() >= 0 and seq.max() < n
            and np.array_equal(seq[:, 0], np.arange(n))
            and (np.diff(np.sort(seq, axis=1), axis=1) > 0).all(), "螺旋序列异常")
    # 正式模板的拓扑是单边界圆盘，V - E + F = 1。
    require(edges.shape == (n + len(faces) - 1, 2) and edges.min() >= 0 and edges.max() < n
            and np.all(edges[:, 0] < edges[:, 1]), "模板边索引异常")


def validate_mapping(data, t, s):
    idx, d = data["knn_indices"], data["distances_mm"]
    w, r = data["knn_weights"], data["relative_position"]
    require(idx.shape == w.shape == d.shape == (len(t), cfg.KNN_K)
            and idx.min() >= 0 and idx.max() < len(s) and r.shape == t.shape
            and (np.diff(np.sort(idx, axis=1), axis=1) > 0).all(), "KNN 索引异常")
    delta = t[:, None].astype(np.float64) - s[idx]
    require(np.allclose(d, np.linalg.norm(delta, axis=2), atol=1e-5)
            and np.all(np.diff(d, axis=1) >= 0), "KNN 距离异常")
    expected = 1 / (d + cfg.KNN_EPS_MM)
    require(np.allclose(w, expected / expected.sum(1, keepdims=True))
            and np.allclose(w.sum(1), 1, rtol=0, atol=1e-6), "KNN 权重异常")
    require(np.allclose(r, (delta * w[..., None]).sum(1) / cfg.SCALE_MM, atol=1e-6),
            "模板到骨的相对位置异常")


def cache(path, metadata, build, validate, args):
    def check(arrays):
        for k, value in metadata.items():
            require(k in arrays and np.array_equal(arrays[k], value),
                    f"{path} 的 {k} 不匹配，核实后用 --rebuild 重算")
        for key, a in arrays.items():
            if a.dtype.kind == "f":
                require(np.isfinite(a).all(), f"{path} 的 {key} 存在非有限值")
        validate(arrays)

    if args.check or (path.exists() and not args.rebuild):
        with np.load(path, allow_pickle=False) as z:
            check(dict(z))
        print("已校验", path.relative_to(cfg.ROOT), flush=True)
        return

    print("正在计算", path.relative_to(cfg.ROOT), flush=True)
    start = perf_counter()
    arrays = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(tmp, **arrays, **metadata)
        with np.load(tmp, allow_pickle=False) as z:
            check(dict(z))
        if args.rebuild:
            tmp.replace(path)
        else:
            tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"已写入并回读校验 {path.name}，耗时 {perf_counter()-start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="按指定病例生成模型几何缓存")
    parser.add_argument("cases", type=case_name, nargs="+", metavar="001")
    parser.add_argument("--skull-only", action="store_true", help="只准备骨面和公共模板，供无标签预测使用")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只校验输入及现有缓存")
    mode.add_argument("--rebuild", action="store_true", help="重算公共模板和指定病例的缓存")
    args = parser.parse_args()
    require(Path(diffusion_net.__file__).resolve().parent == cfg.DIFFUSION_SRC / "diffusion_net",
            "DiffusionNet 来源异常")
    require(cfg.SCALE_MM > 0 and cfg.KNN_K >= 2 and cfg.KNN_EPS_MM > 0
            and min(cfg.K_EIG, cfg.SPIRAL_DILATION, cfg.SPIRAL_LENGTH) > 0, "配置参数无效")
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.set_num_threads(4)
    t, faces, _ = load_template()
    base = dict(cache_version=cfg.CACHE_VERSION, reference_patient=cfg.REFERENCE,
                origin_mm=cfg.ORIGIN_MM, scale_mm=cfg.SCALE_MM)
    template_meta = dict(**base, template_id=cfg.TEMPLATE_ID, template_hash=cfg.TEMPLATE_HASH)
    print(f"模板 {cfg.TEMPLATE_ID}，{len(t)} 点，{len(faces)} 面", flush=True)
    cache(cfg.CACHE / "template/topology.npz",
          dict(**template_meta, length=cfg.SPIRAL_LENGTH, dilation=cfg.SPIRAL_DILATION),
          lambda: template_topology(faces, len(t)), lambda data: validate_topology(data, len(t), faces), args)
    for case in dict.fromkeys(args.cases):
        if not args.skull_only:
            check_label(case, t, faces)
        s, f, info = bone_mesh(case)
        print(f"{case} 头骨 {len(s)} 点，{len(f)} 面", flush=True)
        folder = cfg.CACHE / "skull" / case
        cache(folder / "operators.npz",
              dict(**base, **info, k_eig=cfg.K_EIG, diffusion_commit=cfg.DIFFUSION_COMMIT),
              lambda: operators(s, f), lambda data: validate_operators(data, s, f), args)
        cache(folder / "mapping.npz",
              dict(**template_meta, **info, k=cfg.KNN_K, eps_mm=cfg.KNN_EPS_MM),
              lambda: mapping(t, s), lambda data: validate_mapping(data, t, s), args)


if __name__ == "__main__":
    # 小规模稀疏特征分解时，避免多线程 BLAS 与 PyTorch 过度抢占 CPU。
    with threadpool_limits(limits=1, user_api="blas"):
        main()

