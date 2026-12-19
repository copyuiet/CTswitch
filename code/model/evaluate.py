"""训练验证与独立测试共用的评估。距离在 019 参考空间直接以毫米计算。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

if __package__:
    from . import config as cfg, preprocess as prep
else:
    import config as cfg
    import preprocess as prep

import run_spare as spare


def load_split(path=cfg.SPLIT):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = cfg.SPLIT_COUNTS
    if not isinstance(raw, dict) or set(raw) != set(counts) or any(
            not isinstance(raw[k], list) or len(raw[k]) != n for k, n in counts.items()):
        raise ValueError("split.json 需要 " + "、".join(f"{k} {n} 例" for k, n in counts.items()))
    try:
        split = {k: [prep.case_name(c) for c in raw[k]] for k in counts}
    except (argparse.ArgumentTypeError, TypeError) as exc:
        raise ValueError("划分中的病例应为三位编号字符串或 patient_test") from exc
    all_ids = set().union(*split.values())
    expected = {f"patient_{i:03d}" for i in range(1, 92)} | {cfg.TEST_CASE}
    if all_ids != expected or sum(map(len, split.values())) != len(all_ids):
        raise ValueError("001～091 和 patient_test 必须全部出现且互不重复")
    if cfg.TEST_CASE not in split["test"]:
        raise ValueError("patient_test 必须留在测试集")
    if not {cfg.REFERENCE, cfg.TEMPLATE_ID[:11]} <= set(split["train"]):
        raise ValueError("参考骨和模板来源必须在训练集")
    return split


def check_files(cases, surfaces):
    """只检查本阶段需要的文件。Dataset 读取时另行校验内容。"""
    missing = []
    for path in (cfg.TEMPLATE, cfg.CACHE / "template/topology.npz"):
        if not path.is_file():
            missing.append(str(path))
    uncached = []
    for c in cases:
        folder = cfg.CACHE / "skull" / c
        if not all((folder / name).is_file() for name in ("operators.npz", "mapping.npz")):
            uncached.append(c if c == cfg.TEST_CASE else c.removeprefix("patient_"))
        if not (cfg.LABELS / c / "face.npz").is_file():
            missing.append(f"{c} SPARE 标签")
        if c in surfaces and not (cfg.TARGETS / c / "face.stl").is_file():
            missing.append(f"{c} 真实人脸")
    if uncached:
        missing.append(f"缺少 {len(uncached)} 例缓存，可在项目根目录运行\n"
                       "python -B code/model/preprocess.py " + " ".join(uncached))
    if missing:
        raise FileNotFoundError("\n".join(missing))


def geometry_settings():
    return dict(template=cfg.TEMPLATE_ID, template_hash=cfg.TEMPLATE_HASH,
                reference=cfg.REFERENCE, origin_mm=list(cfg.ORIGIN_MM), scale_mm=cfg.SCALE_MM,
                common_window=list(cfg.COMMON_WINDOW), samples=spare.SAMPLES, seed=spare.SEED,
                edge_ratio_limit=cfg.EDGE_RATIO_LIMIT, knn=cfg.KNN_K, k_eig=cfg.K_EIG,
                spiral=[cfg.SPIRAL_LENGTH, cfg.SPIRAL_DILATION], diffusion=cfg.DIFFUSION_COMMIT)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def average(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key, v in rows[0].items() if isinstance(v, (int, float))}


def to_mm(vertices):
    return vertices.detach().cpu().numpy().astype(np.float64) * cfg.SCALE_MM + cfg.ORIGIN_MM


def common(points):
    x, y, z = points.T
    width, rear, bottom, top = cfg.COMMON_WINDOW
    return (np.abs(x) <= width) & (y < rear) & (z >= bottom) & (z <= top)


def mesh(vertices, faces):
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True))
    cells = vtkCellArray()
    indices = np.ascontiguousarray(faces.ravel(), dtype=np.int64)
    cells.SetData(3, numpy_to_vtkIdTypeArray(indices, deep=True))
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def surface(vertices, faces):
    return spare.locator(mesh(vertices, faces)), spare.sample_surface(vertices, faces)


def surface_metrics(pred, target):
    """源面按面积取样，查询对侧完整三角面，按源点的固定窗口分区。"""
    tree, x = pred
    other, y = target
    a, b = spare.distances(other, x), spare.distances(tree, y)
    out = {"full_assd_mm": float((a.mean() + b.mean()) / 2)}
    for prefix, mask in (("common", common), ("central", spare.central)):
        u, v = a[mask(x)], b[mask(y)]
        if not len(u) or not len(v):
            raise ValueError(f"{prefix} 窗口无样本，请检查配准、尺度或网络输出")
        out[prefix + "_assd_mm"] = float((u.mean() + v.mean()) / 2)
        if prefix == "common":
            out.update(pred_to_gt_mm=float(u.mean()), gt_to_pred_mm=float(v.mean()),
                       pred_area_pct=100 * len(u) / len(a), gt_area_pct=100 * len(v) / len(b),
                       p95_mm=float(np.percentile(np.concatenate([u, v]), 95)))
            for limit in (1, 2, 5):
                out[f"within_{limit}mm_pct"] = float(50 * ((u <= limit).mean() + (v <= limit).mean()))
    return out


def edge_lengths(v, edges):
    i, j = edges.T
    return np.linalg.norm(v[i] - v[j], axis=1)


def quality(poly, v, faces, edges, fitted):
    a, b, c = v[faces].transpose(1, 0, 2)
    degenerate = int((np.linalg.norm(np.cross(b-a, c-a), axis=1) <= 1e-12).sum())
    if degenerate:
        raise ValueError(f"预测出现 {degenerate} 个退化面，停止导出无效 STL")
    _, _, sharp = spare.template.mesh_attributes(v, faces)
    pairs = spare.intersections(poly, v, faces)
    ratio = edge_lengths(v, edges) / np.maximum(edge_lengths(fitted, edges), 1e-12)
    abnormal = (ratio > cfg.EDGE_RATIO_LIMIT) | (ratio < 1 / cfg.EDGE_RATIO_LIMIT)
    return dict(degenerate_faces=degenerate, sharp_edges=len(sharp), intersecting_pairs=len(pairs),
                abnormal_edge_pct=float(100 * abnormal.mean()))


class Evaluator:
    """训练时只缓存验证患者的固定真实表面，与模型前向完全分离。"""

    def __init__(self, template):
        self.faces = template["faces"].cpu().numpy()
        self.edges = template["edges"].cpu().numpy()
        self.refs = {}

    def reference(self, case):
        if case not in self.refs:
            path = cfg.TARGETS / case / "face.stl"
            with np.load(cfg.LABELS / case / "face.npz", allow_pickle=False) as label:
                if prep.file_hash(path) != label["target_sha256"].item():
                    raise ValueError(f"{case} 高精度人脸与 SPARE 的拟合目标不匹配")
            poly, v, f = spare.read_mesh(path)
            self.refs[case] = spare.locator(poly), spare.sample_surface(v, f)
        return self.refs[case]

    def score(self, case, predicted, fitted, *, check_mesh=True):
        if predicted.shape != fitted.shape or not np.isfinite(predicted).all():
            raise ValueError(f"{case} 预测坐标异常")
        errors = np.linalg.norm(predicted - fitted, axis=1)
        pred = surface(predicted, self.faces)
        row = dict(case=case, mpve_mm=float(errors.mean()), rmse_mm=float(np.sqrt((errors**2).mean())))
        row.update(surface_metrics(pred, self.reference(case)))
        if check_mesh:
            row.update(quality(pred[0].GetDataSet(), predicted, self.faces, self.edges, fitted))
        return row

    def matching(self, predictions, folder):
        """最终权重的交叉配对诊断。矩阵不参与学习率调整、早停或权重选择。"""
        rows = []
        hits, correct, swapped = [], [], []
        for case, vertices in predictions.items():
            pred = surface(vertices, self.faces)
            distances = {c: surface_metrics(pred, self.reference(c))["common_assd_mm"]
                         for c in predictions}
            rows.append(dict(case=case, **distances))
            correct.append(distances[case])
            others = [d for c, d in distances.items() if c != case]
            swapped.extend(others)
            hits.append(distances[case] < min(others))
        write_csv(folder / "matching_mm.csv", rows)
        return dict(matched_mm=float(np.mean(correct)), mismatched_mm=float(np.mean(swapped)),
                    unique_top1_pct=float(100 * np.mean(hits)))
