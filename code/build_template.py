"""从已配准的 055 重建正式 3.0 模板，完成去耳、左颞修复、右鼻孔调整和固定拓扑优化。

python -B build_template.py          首次生成 template/，已有目录只校验，不覆盖
python -B build_template.py --check  只读校验三种格式及输入文件

PLY 供 SPARE 使用，NPZ 保存顶点、零基面索引、法向、边界和版本信息。
STL 仅供查看。裁切后保留原始相对点序和面序，原编号映射存入 NPZ。
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# 和现有简化脚本共用项目环境，支持直接在 PowerShell 运行。
if __name__ == "__main__":
    python = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.executable) != python:
        sys.exit(subprocess.call([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator
from vtkmodules.vtkIOGeometry import vtkSTLReader
from vtkmodules.vtkIOPLY import vtkPLYReader


ROOT = Path(__file__).resolve().parents[1]
PATIENT = "patient_055"
REFERENCE = "patient_019"
SOURCE = ROOT / "meshdata_aligned" / PATIENT / "face.stl"
HIGH_RES = ROOT / "face_aligned" / PATIENT / "face.stl"
OUTPUT = ROOT / "template"
TEMPLATE_ID = "patient_055_rim2_quality_v3"
TEMPLATE_HASH = "988e10456e9713d1cab05fc4ef89549f9a336732dc9c0ef1a068c2e6b7179019"
RIM2_HASH = "0a6b1cf828b4e49acdba1deaf1863777514c5dbebe5cf80671c76fce3116aaa2"
# 人工选定的两条耳区切线，使用原始 055 零基顶点编号。
LEFT_CUT = [
    4182, 4184, 4407, 4705, 4842, 4965, 5088, 5354, 5585, 5777, 5964, 5965,
    6061, 6239, 6414, 6592, 6928, 7201, 7691, 7836, 8168, 8736, 8968, 9863,
    10098, 10283, 10469, 11117, 11747, 11976, 12310, 12424, 12748, 12906,
    13166, 13427, 13632, 13729, 13932, 14334, 14815, 15326, 15661, 16227,
    16527, 16931, 17083, 17485, 17569, 17734, 18014, 18070, 18296, 18374,
    18624, 18693, 18692, 18835, 18976, 19389,
]
RIGHT_CUT = [
    4963, 5086, 4964, 5244, 5775, 5878, 6057, 6236, 6515, 6663, 6749, 7032,
    7547, 7670, 8368, 9425, 9842, 10265, 10619, 10617, 10953, 11241, 11347,
    11715, 11850,
]
STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def indexed_mesh(raw):
    """只合并同坐标的角点，不使用容差，避免把相邻的上下唇连接起来。"""
    count = int.from_bytes(raw[80:84], "little")
    if not count or len(raw) != 84 + count * STL.itemsize:
        raise ValueError("输入不是完整的二进制 STL")
    triangles = np.frombuffer(raw, dtype=STL, offset=84)["vertices"]
    if not np.isfinite(triangles).all():
        raise ValueError("STL 中存在无效坐标")
    coords, first, inverse = np.unique(
        triangles.reshape(-1, 3), axis=0, return_index=True, return_inverse=True
    )
    order = first.argsort()
    vertices = coords[order]
    faces = order.argsort()[inverse.reshape(-1, 3)].astype("<i4")
    if (len(vertices), len(faces)) != (29108, 57488):
        raise ValueError("输入规模与已选定的 055 模板不一致，请复核数据来源")
    if not np.array_equal(vertices[faces], triangles):
        raise ValueError("索引化过程中三角面坐标或顺序改变")
    return vertices, faces


def mesh_attributes(vertices, faces):
    """检查连通性、面绕向及开口，按 OpenMesh 的方式累加单位面法向。"""
    n = len(vertices)
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("存在重复三角面")
    a, b, c = vertices.astype(np.float64)[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cross, axis=1)
    if np.any(area2 == 0):
        raise ValueError("存在零面积三角面")
    unit = cross / area2[:, None]
    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in faces.T:
        np.add.at(normals, corner, unit)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("存在无法定义法向的顶点")
    normals /= lengths[:, None]

    start = faces.ravel()
    end = np.roll(faces, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(start), dtype=bool), (start, end)), shape=(n, n))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("模板应只有一个连通区域")
    edges = np.stack((np.minimum(start, end), np.maximum(start, end)), axis=1)
    unique, index, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    balance = np.bincount(index, weights=np.where(start < end, 1, -1))
    if np.any(counts > 2) or np.any(balance[counts == 2] != 0):
        raise ValueError("存在非流形边或相邻三角面绕向冲突")
    boundary = unique[counts == 1]
    degree = np.bincount(boundary.ravel(), minlength=n)
    if np.any((degree != 0) & (degree != 2)) or n - len(unique) + len(faces) != 1:
        raise ValueError("模板的开放边界或欧拉示性数异常")

    # 保留侧面折角，记录相邻面法向夹角超过 90 度的边，供后续复核。
    order = index.argsort()
    paired = np.flatnonzero(np.diff(index[order]) == 0)
    left = unit[order[paired] // 3]
    right = unit[order[paired + 1] // 3]
    sharp = unique[counts == 2][np.sum(left * right, axis=1) < 0]
    return normals.astype("<f4"), degree > 0, sharp


def crop_ears(vertices, faces):
    """暂时断开切线上的边，保留最大连通分量并放回切线顶点。"""
    cut = LEFT_CUT + RIGHT_CUT
    start, end = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    valid = ~np.isin(start, cut) & ~np.isin(end, cut)
    graph = coo_matrix((np.ones(valid.sum(), bool), (start[valid], end[valid])),
                       shape=(len(vertices), len(vertices)))
    _, labels = connected_components(graph, directed=False)
    keep = labels == np.bincount(labels).argmax()
    keep[cut] = True
    ids = np.flatnonzero(keep).astype("<i4")
    face_ids = np.flatnonzero(keep[faces].all(axis=1)).astype("<i4")
    remap = np.cumsum(keep, dtype="<i4") - 1
    return vertices[ids], remap[faces[face_ids]], ids, face_ids


def repair_temple(vertices, faces, index):
    """将左颞部折回点的四邻点均值投影到未化简的 055 表面。"""
    incident = np.flatnonzero((faces == index).any(axis=1))
    neighbors = np.setdiff1d(faces[incident], [index])
    np.testing.assert_array_equal(neighbors, [13704, 14157, 14309, 14409])
    center = vertices[neighbors].astype(float).mean(axis=0)
    reader = vtkSTLReader()
    reader.SetFileName(str(HIGH_RES))
    reader.Update()
    if reader.GetErrorCode() or not reader.GetOutput().GetNumberOfPolys():
        raise ValueError(f"高精度参考面读取失败 {HIGH_RES}")
    locator = vtkStaticCellLocator()
    locator.SetDataSet(reader.GetOutput())
    locator.BuildLocator()
    point = [0., 0., 0.]
    locator.FindClosestPoint(center, point, vtkGenericCell(), reference(0), reference(0), reference(0.))
    vertices[index] = point
    return incident


def adjust_right_nostril(vertices):
    """复现 rim2。按 019 空间 LPS 毫米坐标调整鼻孔和鼻翼沟，保护中线附近的内缘。"""
    v = vertices.astype(np.float64)
    radius = np.linalg.norm((v - [-11, -248, -783]) / [15, 19, 19], axis=1)
    a = ((1 - radius) / 0.78).clip(0, 1)
    shifted = v + (a * a * (3 - 2 * a))[:, None] * [-2.6, 0, 0]

    groove = (v - [-20, -242, -783]) / [8, 8, 13]
    r = np.linalg.norm(groove, axis=1).clip(0, 1)
    shifted[:, 1] -= 0.85 * (1 - r * r) ** 2

    q = ((-v[:, 0] - 2) / 8).clip(0, 1)
    taper = q * q * (3 - 2 * q)
    adjusted = (v + (shifted - v) * (0.75 * taper[:, None])).astype("<f4")
    return adjusted, np.flatnonzero(np.any(adjusted != vertices, axis=1))


def face_geometry(vertices, faces):
    """返回单位面法向、最小内角（度）和最小高（毫米）。"""
    p = vertices[faces].astype(float)
    edges = np.roll(p, -1, axis=1) - p
    cross = np.cross(edges[:, 0], edges[:, 1])
    area2 = np.linalg.norm(cross, axis=1)
    normal = cross / area2[:, None]
    lengths = np.sort(np.linalg.norm(edges, axis=2), axis=1)
    altitude = area2 / lengths[:, 2]
    angle = np.degrees(np.arcsin(np.clip(altitude / lengths[:, 1], 0, 1)))
    return normal, angle, altitude


def face_adjacency(faces):
    """按共享内部边列出相邻面号对，跳过开口边界。"""
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    _, inverse = np.unique(np.sort(edges, axis=1), return_inverse=True, axis=0)
    inverse = inverse.ravel()
    order = inverse.argsort()
    i = np.flatnonzero(np.diff(inverse[order]) == 0)
    return np.column_stack([order[i] // 3, order[i + 1] // 3])


def normal_angles(normals, adjacent):
    dot = (normals[adjacent[:, 0]] * normals[adjacent[:, 1]]).sum(1)
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


def optimize_quality(vertices, faces, boundary):
    """最小化局部位移，限制面形、局部法向和相邻折角。仅以模板几何为输入。"""
    v = vertices.astype(float)
    adj = face_adjacency(faces)
    normal, angle, _ = face_geometry(v, faces)
    tilt = normal_angles(normal, adj)
    max_tilt = np.zeros(len(faces))
    for pair in adj.T:
        np.maximum.at(max_tilt, pair, tilt)
    # 17683 是右鼻孔内缘曾出现局部压缩的三角面，专门留出高度余量。
    targets = np.flatnonzero((angle < 2) | ((max_tilt > 60) & (angle < 5) &
                             ~boundary[faces].any(axis=1)) | (np.arange(len(faces)) == 17683))
    for i in targets[np.argsort(angle[targets])]:
        ids = faces[i][~boundary[faces[i]]]
        incident = np.flatnonzero(np.isin(faces, ids).any(axis=1))
        neighbors = adj[np.isin(adj, incident).any(axis=1)]
        subset = np.unique(neighbors)
        local_adj = np.searchsorted(subset, neighbors)
        target = np.searchsorted(subset, i)
        changed = np.searchsorted(subset, incident)
        local_ids, inverse = np.unique(faces[subset], return_inverse=True)
        f = inverse.reshape(-1, 3)
        loc = np.searchsorted(local_ids, ids)
        points = v[local_ids].copy()
        old_n, old_a, old_h = face_geometry(points, f)
        angles = normal_angles(old_n, local_adj)
        # 邻接面作为局部方向参考，不强迫薄片保留其异常法向。
        reference = old_n.copy()
        for m in loc:
            ring = np.flatnonzero((f == m).any(axis=1))
            good = ring[(ring != target) & (old_a[ring] > 3)]
            reference[target] += 3*old_n[good].sum(axis=0)
        reference[target] /= np.linalg.norm(reference[target])
        min_cos = np.cos(np.deg2rad(np.maximum(angles + 1, 38).clip(max=82)))
        min_cos[(local_adj == target).any(axis=1)] = np.cos(np.deg2rad(30 if i != 17683 else 40))
        base = v[ids].copy()

        def objective(d):
            dv = d.reshape(-1, 3)
            # 尽量沿各顶点切平面移动，避免改变面部轮廓。
            return np.sum(dv**2) + 15*np.sum((dv @ reference[target])**2)

        def constraints(d):
            points[loc] = base + d.reshape(-1, 3)
            n, a, h = face_geometry(points, f)
            dot = (n[local_adj[:, 0]]*n[local_adj[:, 1]]).sum(1)
            return np.r_[(a[changed]-lower_a[changed])/10, h[changed]-lower_h[changed],
                         dot-min_cos, (n[changed]*reference[changed]).sum(1)-0.45,
                         0.55**2-(d.reshape(-1, 3)**2).sum(1)]

        for scale in (1., .8, .6, .45):
            lower_a = np.minimum(old_a*.92, 6.)
            lower_h = np.minimum(old_h*.92, .16)
            lower_a[target] = (20 if i == 17683 else 6)*scale
            lower_h[target] = (.32 if i == 17683 else .20)*scale
            # 按邻域法向给出小的展开初值，避免从几乎共线的局部极小值起步。
            tri = v[faces[i]]
            direction = np.cross(np.roll(tri,-1,axis=0)-np.roll(tri,1,axis=0),reference[target])
            start = .12*direction[~boundary[faces[i]]]/np.max(np.linalg.norm(direction,axis=1))
            sol = minimize(objective, start.ravel(), method="SLSQP",
                           constraints={"type": "ineq", "fun": constraints},
                           options={"ftol": 1e-10, "maxiter": 100})
            if np.min(constraints(sol.x)) >= -1e-6:
                v[ids] = base + sol.x.reshape(-1, 3)
                break
        else:
            raise ValueError(f'无法满足面 {i} 的约束')
    return v.astype('<f4'), targets


def build_arrays(raw):
    if not raw[:80].startswith(f"Rigid registration to {REFERENCE}. SPACE=LPS".encode("ascii")):
        raise ValueError("请使用已对齐到 019 的 LPS 网格")
    original, triangles = indexed_mesh(raw)
    original_hash = hashlib.sha256(original.tobytes() + triangles.tobytes()).hexdigest()
    if original_hash != "b2ae943a97cd46862254ab062e0b85ef1a84e297440963ffea722a983a63dd62":
        raise ValueError("055 原始网格或编号已变，无法复用切线")
    vertices, faces, ids, face_ids = crop_ears(original, triangles)
    index = 14308
    before = vertices[index].astype(float)
    reference_hash = hashlib.sha256(HIGH_RES.read_bytes()).hexdigest()
    if reference_hash != "bfc8f5fd3788870a8ed1b7fa5cf6ebe6cdd39a05d725b964fac31a0087b69db2":
        raise ValueError("高精度 055 来源已变，请复核")
    incident = repair_temple(vertices, faces, index)
    rim2, nose_ids = adjust_right_nostril(vertices)
    parent_hash = hashlib.sha256(rim2.tobytes() + faces.tobytes()).hexdigest()
    if parent_hash != RIM2_HASH:
        raise ValueError("优化前的 055 中间网格不匹配，请复核输入和点序")
    _, fixed_boundary, _ = mesh_attributes(rim2, faces)
    vertices, target_ids = optimize_quality(rim2, faces, fixed_boundary)
    moved = np.flatnonzero(np.any(vertices != rim2, axis=1))
    normals, boundary, sharp = mesh_attributes(vertices, faces)
    np.testing.assert_array_equal(boundary, fixed_boundary)
    np.testing.assert_array_equal(vertices[boundary], rim2[boundary])
    np.testing.assert_array_equal(vertices[index], rim2[index])
    if face_geometry(vertices, faces)[1].min() < 2 or len(sharp):
        raise ValueError("3.0 模板仍有小于 2° 的内角或超过 90° 的邻面折角")
    digest = hashlib.sha256(vertices.tobytes())
    digest.update(faces.tobytes())
    if digest.hexdigest() != TEMPLATE_HASH:
        raise ValueError("重建结果与正式 055 3.0 模板不一致")
    return dict(
        vertices=vertices, faces=faces, normals=normals, boundary_mask=boundary,
        sharp_edges=sharp, template_id=TEMPLATE_ID, source_patient=PATIENT,
        original_vertex_ids=ids, original_face_ids=face_ids,
        left_cut_path_original_ids=LEFT_CUT, right_cut_path_original_ids=RIGHT_CUT,
        repaired_vertex_id=index, repaired_face_ids=incident, vertex_before=before,
        repair_reference=HIGH_RES.relative_to(ROOT).as_posix(), repair_sha256=reference_hash,
        original_template_hash=original_hash, parent_template_hash=parent_hash,
        reference_patient=REFERENCE, coordinate_system="LPS", unit="mm",
        source_file=SOURCE.relative_to(ROOT).as_posix(),
        source_sha256=hashlib.sha256(raw).hexdigest(), template_hash=digest.hexdigest(),
        nose_edited_ids=nose_ids,
        optimized_face_ids=target_ids, optimized_vertex_ids=moved,
    )


def write_ply(path, vertices, normals, faces):
    """二进制 PLY 直接写入 float32 坐标与法向，避免文本舍入或顶点重排。"""
    header = f"""ply
format binary_little_endian 1.0
comment SPACE=LPS unit=mm
element vertex {len(vertices)}
property float x
property float y
property float z
property float nx
property float ny
property float nz
element face {len(faces)}
property list uchar int vertex_indices
end_header
"""
    triangles = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", 3)])
    triangles["count"] = 3
    triangles["indices"] = faces
    with path.open("xb") as stream:
        stream.write(header.encode("ascii"))
        np.column_stack((vertices, normals)).astype("<f4", copy=False).tofile(stream)
        triangles.tofile(stream)


def stl_bytes(vertices, faces, label):
    records = np.zeros(len(faces), dtype=STL)
    records["vertices"] = vertices[faces]
    a, b, c = records["vertices"].astype(float).transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    records["normal"] = cross / np.linalg.norm(cross, axis=1)[:, None]
    header = f"{label}. SPACE=LPS unit=mm".encode("ascii").ljust(80, b"\0")
    return header + len(faces).to_bytes(4, "little") + records.tobytes()


def verify(folder, raw, expected):
    if (folder / "template.stl").read_bytes() != stl_bytes(expected["vertices"], expected["faces"], TEMPLATE_ID):
        raise ValueError("STL 与正式 055 3.0 网格不一致")
    with np.load(folder / "template.npz", allow_pickle=False) as saved:
        for key, value in expected.items():
            actual = saved[key]
            if actual.dtype != np.asarray(value).dtype or not np.array_equal(actual, value):
                raise ValueError(f"NPZ 校验失败：{key}")

    reader = vtkPLYReader()
    reader.SetFileName(str(folder / "template.ply"))
    reader.Update()
    mesh = reader.GetOutput()
    cells = mesh.GetPolys()
    if (reader.GetErrorCode() or mesh.GetNumberOfPoints() != len(expected["vertices"])
            or mesh.GetNumberOfPolys() != len(expected["faces"])
            or not np.all(np.diff(vtk_to_numpy(cells.GetOffsetsArray())) == 3)
            or mesh.GetPointData().GetNormals() is None):
        raise ValueError("PLY 网格缺失顶点、三角面或法向")
    arrays = dict(vertices=vtk_to_numpy(mesh.GetPoints().GetData()),
                  faces=vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1, 3),
                  normals=vtk_to_numpy(mesh.GetPointData().GetNormals()))
    for key, values in arrays.items():
        if not np.array_equal(values, expected[key]):
            raise ValueError(f"PLY 校验失败：{key}")
    if SOURCE.read_bytes() != raw:
        raise RuntimeError("校验期间源文件已发生改变")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只读核验已有模板")
    args = parser.parse_args()
    raw = SOURCE.read_bytes()
    arrays = build_arrays(raw)
    if args.check or OUTPUT.exists():
        verify(OUTPUT, raw, arrays)
        print("已有模板校验通过，未写入文件")
    else:
        # 同卷暂存，三种格式全部回读通过后才整体发布，避免半成品和覆盖。
        with TemporaryDirectory(dir=ROOT, prefix=".build_template_") as temp:
            stage = Path(temp) / "template"
            stage.mkdir()
            write_ply(stage / "template.ply", arrays["vertices"], arrays["normals"], arrays["faces"])
            np.savez_compressed(stage / "template.npz", **arrays)
            (stage / "template.stl").write_bytes(stl_bytes(arrays["vertices"], arrays["faces"], TEMPLATE_ID))
            verify(stage, raw, arrays)
            stage.rename(OUTPUT)
        print(f"已生成并校验 {OUTPUT}")
    print(f"顶点 {len(arrays['vertices']):,}，三角面 {len(arrays['faces']):,}，"
          f"边界顶点 {arrays['boundary_mask'].sum()}，大折角边 {len(arrays['sharp_edges'])}")
    print(f"模板 {TEMPLATE_ID}，几何 SHA-256 {arrays['template_hash']}")


if __name__ == "__main__":
    main()
