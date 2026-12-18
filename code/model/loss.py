"""V1：位移 Huber，以及同拓扑预测脸和 SPARE 标签之间的几何损失。"""
import torch
from torch.nn import functional as F

if __package__:
    from . import config as cfg
else:
    import config as cfg


def displacement_huber(pred: torch.Tensor, target: torch.Tensor, *, delta_mm=1.0):
    """输入为网络尺度的 [M,3] 位移。还原到 mm 后对全部顶点和坐标取平均。"""
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 3 or not len(pred):
        raise ValueError("预测位移和目标位移必须是相同尺寸的非空 [M,3] 张量")
    return F.huber_loss(pred * cfg.SCALE_MM, target * cfg.SCALE_MM,
                        reduction="mean", delta=delta_mm)


def face_normals(vertices, faces):
    """以面表绕向确定单位法向。先将边向量还原为 mm，避免叉积量级过小。"""
    a, b, c = vertices[faces].unbind(dim=1)
    cross = torch.linalg.cross((b - a) * cfg.SCALE_MM, (c - a) * cfg.SCALE_MM)
    return F.normalize(cross, dim=1, eps=1e-8)


def edge_lengths_mm(vertices, edges):
    i, j = edges.unbind(dim=1)
    return torch.linalg.vector_norm(vertices[i] - vertices[j], dim=1) * cfg.SCALE_MM


class LaplacianLoss(torch.nn.Module):
    """比较同拓扑人脸的一环均匀拉普拉斯坐标，每点平方范数取平均，单位 mm²。"""

    def __init__(self, target_vertices, edges):
        super().__init__()
        # 模板边表每条无向边只出现一次，汇总邻居时按两个方向计算。
        degree = torch.bincount(edges.reshape(-1), minlength=len(target_vertices))
        if len(degree) != len(target_vertices) or (degree == 0).any():
            raise ValueError("拉普拉斯邻域存在孤立点或无效索引")
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("degree", degree[:, None], persistent=False)
        self.register_buffer("target", target_vertices.detach(), persistent=False)

    def forward(self, vertices):
        # L(V) - L(R) = L(V - R)，共同的坐标原点抵消。
        residual = (vertices - self.target) * cfg.SCALE_MM
        i, j = self.edges.unbind(dim=1)
        neighbors = torch.zeros_like(residual)
        neighbors.index_add_(0, i, residual[j])
        neighbors.index_add_(0, j, residual[i])
        delta = residual - neighbors / self.degree
        return delta.square().sum(dim=1).mean()


class GeometryLoss(torch.nn.Module):
    """单病例固定监督目标，缓存目标面法向与边长，不进入模型前向。"""

    def __init__(self, target_vertices, faces, edges):
        super().__init__()
        self.register_buffer("faces", faces, persistent=False)
        self.register_buffer("edges", edges, persistent=False)
        target = target_vertices.detach()
        self.register_buffer("normals", face_normals(target, faces), persistent=False)
        self.register_buffer("lengths", edge_lengths_mm(target, edges), persistent=False)

    def forward(self, vertices):
        normals = face_normals(vertices, self.faces)
        # 不取绝对值，反向面应受惩罚。每个三角面等权，每条无向边只计一次。
        cosine = (normals * self.normals).sum(dim=1).clamp(-1, 1)
        normal = (1 - cosine).mean()
        edge = F.l1_loss(edge_lengths_mm(vertices, self.edges), self.lengths)
        return normal, edge
