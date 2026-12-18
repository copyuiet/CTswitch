"""按病例读取第一阶段缓存。只读 CPU 数据，骨输入、模板和监督标签相互独立。

示例：
    ds = SkullFaceDataset(["001"], supervised=True)
    item = next(iter(make_loader(ds)))
    skull, mapping = item["skull"], item["mapping"]
    template = ds.template
推理使用 supervised=False，完全跳过患者的拟合脸及真实脸。
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if __package__:
    from . import config as cfg, preprocess as prep
else:
    import config as cfg
    import preprocess as prep


def _read(path, **metadata):
    with np.load(path, allow_pickle=False) as archive:
        for key, value in metadata.items():
            if key not in archive or not np.array_equal(archive[key], value):
                raise ValueError(f"{path} 的 {key} 不匹配，请核对第一阶段缓存")
        data = {key: archive[key] for key in archive.files if key not in metadata}
    for key, a in data.items():
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError(f"{path} 的 {key} 含非有限值")
    return data


def _tensors(arrays, names):
    # 所有索引用 torch.long，几何量和网络特征用 float32。
    return {key: torch.from_numpy(arrays[key]).long() if arrays[key].dtype.kind in "iu"
            else torch.from_numpy(arrays[key]).float() for key in names}


class SkullFaceDataset(Dataset):
    """显式指定病例，避免扫描目录时误混训练集和测试集。长度量默认使用网络尺度。"""

    def __init__(self, cases, *, supervised=True, load_surface=False):
        if isinstance(cases, str):
            cases = [cases]
        self.cases = tuple(prep.case_name(c) for c in cases)
        if not self.cases or len(set(self.cases)) != len(self.cases):
            raise ValueError("病例列表不能为空或包含重复编号")
        if load_surface and not supervised:
            raise ValueError("推理模式不允许加载患者真实脸")
        self.supervised = supervised
        self.load_surface = load_surface
        self._base = dict(cache_version=cfg.CACHE_VERSION, reference_patient=cfg.REFERENCE,
                          origin_mm=cfg.ORIGIN_MM, scale_mm=cfg.SCALE_MM)
        self._template_id = dict(template_id=cfg.TEMPLATE_ID, template_hash=cfg.TEMPLATE_HASH)
        self._vertices_mm, faces, normals = prep.load_template()
        topology = _read(cfg.CACHE / "template/topology.npz", **self._base, **self._template_id,
                         length=cfg.SPIRAL_LENGTH, dilation=cfg.SPIRAL_DILATION)
        prep.validate_topology(topology, len(self._vertices_mm), faces)
        self.template = dict(vertices=torch.from_numpy(prep.model_xyz(self._vertices_mm)),
                             normals=torch.from_numpy(normals), faces=torch.from_numpy(faces).long(),
                             **_tensors(topology, ("spiral_indices", "edges")))

    def __len__(self):
        return len(self.cases)

    def _inputs(self, case):
        folder = cfg.CACHE / "skull" / case
        ops = _read(folder / "operators.npz", **self._base, case_id=case,
                    k_eig=cfg.K_EIG, diffusion_commit=cfg.DIFFUSION_COMMIT)
        mapping = _read(folder / "mapping.npz", **self._base, **self._template_id,
                        case_id=case, k=cfg.KNN_K, eps_mm=cfg.KNN_EPS_MM,
                        mesh_hash=ops["mesh_hash"], skull_sha256=ops["skull_sha256"])
        n = len(ops["vertices"])
        f = ops["faces"]
        prep.require(ops["vertices"].shape == ops["normals"].shape == (n, 3)
                     and f.ndim == 2 and f.shape[1] == 3 and 0 <= f.min() and f.max() < n
                     and ops["mass"].shape == (n,) and np.all(ops["mass"] > 0)
                     and ops["evals"].shape == (cfg.K_EIG,)
                     and ops["evecs"].shape == (n, cfg.K_EIG), f"{case} 骨网格或谱数据异常")
        idx, w = mapping["knn_indices"], mapping["knn_weights"]
        m = len(self._vertices_mm)
        prep.require(idx.shape == w.shape == mapping["distances_mm"].shape == (m, cfg.KNN_K)
                     and idx.min() >= 0 and idx.max() < n and np.all(w >= 0)
                     and np.allclose(w.sum(1), 1, rtol=0, atol=1e-6)
                     and mapping["relative_position"].shape == (m, 3), f"{case} 骨面映射异常")
        skull = _tensors(ops, ("vertices", "normals", "faces", "mass", "evals", "evecs"))
        for key in ("L", "gradX", "gradY"):
            skull[key] = prep.sparse_tensor(ops, key)
        return skull, _tensors(mapping, ("knn_indices", "knn_weights", "distances_mm",
                                         "relative_position"))

    def _labels(self, case):
        data = _read(cfg.LABELS / case / "face.npz", **self._template_id, case_id=case,
                     reference_patient=cfg.REFERENCE, coordinate_system="LPS", unit="mm")
        r, d = data["vertices"], data["displacement"]
        prep.require(np.array_equal(data["faces"], self.template["faces"].numpy())
                     and self._vertices_mm.shape == r.shape == d.shape
                     and np.max(np.abs(self._vertices_mm + d - r)) < 1e-4,
                     f"{case} 拟合脸与公共模板不匹配")
        # 位移只缩放，不减坐标原点。保留原始质检信号，不预设解剖可信权重。
        labels = dict(fitted_vertices=torch.from_numpy(prep.model_xyz(r)),
                      displacement=torch.from_numpy(d).float() / cfg.SCALE_MM,
                      boundary_mask=torch.from_numpy(data["boundary_mask"]).bool(),
                      intersection_mask=torch.from_numpy(data["intersection_mask"]).bool(),
                      distance_to_target_mm=torch.from_numpy(data["distance_to_target_mm"]).float())
        if self.load_surface:
            path = cfg.TARGETS / case / "face.stl"
            prep.require(prep.file_hash(path) == data["target_sha256"].item(),
                         f"{case} 真实脸与 SPARE 拟合目标不匹配")
            mesh, v, f = prep.read_mesh(path)
            labels["target_surface"] = dict(vertices=torch.from_numpy(prep.model_xyz(v)),
                                            faces=torch.from_numpy(f.copy()).long())
        return labels

    def __getitem__(self, index):
        case = self.cases[index]
        skull, mapping = self._inputs(case)
        item = dict(case_id=case, skull=skull, mapping=mapping)
        if self.supervised:
            item["labels"] = self._labels(case)
        return item


def make_loader(dataset, *, shuffle=False, num_workers=0):
    """每次返回一个病例，保留不同顶点数与稀疏 COO，避免默认批处理堆叠。"""
    return DataLoader(dataset, batch_size=None, shuffle=shuffle, num_workers=num_workers,
                      generator=torch.Generator().manual_seed(cfg.SEED))
