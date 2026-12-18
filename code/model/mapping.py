"""把单个头骨的逐顶点特征传到固定模板。几何位置和相对向量均使用网络尺度。"""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import config as cfg
else:
    import config as cfg


class GlobalPooling(nn.Module):
    """按骨顶点代表的面积求平均，得到 [1,C]。"""

    def forward(self, h, mass):
        if mass.shape != (len(h),):
            raise ValueError("骨顶点质量与特征行数不一致")
        return (mass / mass.sum()).unsqueeze(0) @ h


class LocalKNNMapping(nn.Module):
    """每行索引对应一个模板点，使用预处理时已归一化的反距离权重。"""

    def forward(self, h, indices, weights):
        if indices.ndim != 2 or indices.shape != weights.shape or indices.shape[1] != cfg.KNN_K:
            raise ValueError(f"KNN 索引和权重应为 [M,{cfg.KNN_K}]")
        # 等价于 (h[indices] * weights[..., None]).sum(1)，不展开 [M,K,C]。
        return F.embedding_bag(indices, h, mode="sum", per_sample_weights=weights.to(h.dtype))


class BoneFaceMapping(nn.Module):
    """V1 融合全局、局部和几何特征。可选的 V2 区域分支由调用方传入。

    region_branch(h, skull, mapping, query) 应返回 [M, OUT_CHANNELS]。
    query 依次拼接局部特征、模板坐标、模板法向和相对位置。
    将来可在 mapping 中加入区域候选索引和有效性掩码，V1 无需这些数据。
    """

    def __init__(self, *, region_branch: nn.Module | None = None):
        super().__init__()
        self.global_pool = GlobalPooling()
        self.local = LocalKNNMapping()
        self.region_branch = region_branch
        branches = 2 if region_branch is None else 3
        self.fusion = nn.Sequential(
            nn.Linear(branches * cfg.OUT_CHANNELS + 9, 2 * cfg.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * cfg.HIDDEN_DIM, cfg.HIDDEN_DIM),
        )

    def forward(self, h, skull, mapping, template_vertices, template_normals):
        m = len(template_vertices)
        if h.shape != (len(skull["vertices"]), cfg.OUT_CHANNELS):
            raise ValueError("头骨特征与编码器配置或骨顶点数不匹配")
        global_features = self.global_pool(h, skull["mass"]).expand(m, -1)
        local = self.local(h, mapping["knn_indices"], mapping["knn_weights"])
        relative = mapping["relative_position"]
        if len(local) != m or relative.shape != (m, 3):
            raise ValueError("映射行数与模板顶点数不一致")
        geometry = torch.cat((template_vertices, template_normals, relative), dim=1)
        features = [global_features, local]
        if self.region_branch is not None:
            query = torch.cat((local, geometry), dim=1)
            region = self.region_branch(h, skull, mapping, query)
            if region.shape != local.shape:
                raise ValueError(f"区域分支应输出 {tuple(local.shape)}，实际为 {tuple(region.shape)}")
            features.append(region)
        return self.fusion(torch.cat([*features, geometry], dim=1))
