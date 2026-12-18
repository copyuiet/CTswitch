r"""头骨到人脸的完整网络。单例自检不训练、不写文件。

在项目根目录运行 code\.venv\Scripts\python.exe -B code/model/network.py 001
训练与推理共用 model(skull, mapping)，返回 (预测顶点, 位移)，均为网络尺度。
"""
import argparse
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

if __package__:
    from . import config as cfg
    from .encoder import SkullEncoder
    from .mapping import BoneFaceMapping
    from .decoder import FaceDecoder
else:
    import config as cfg
    from encoder import SkullEncoder
    from mapping import BoneFaceMapping
    from decoder import FaceDecoder

import torch
from torch import nn
from torch.nn import functional as F


class Skull2FaceNet(nn.Module):
    """用 dataset.template 初始化。默认使用 V1，V2 可通过 region_branch 接入。"""

    def __init__(self, template, *, region_branch=None):
        super().__init__()
        vertices = template["vertices"]
        if (vertices.ndim != 2 or vertices.shape[1] != 3
                or template["normals"].shape != vertices.shape
                or len(template["spiral_indices"]) != len(vertices)):
            raise ValueError("公共模板的顶点、法向和螺旋序列不匹配")
        self.register_buffer("template_vertices", vertices, persistent=False)
        self.register_buffer("template_normals", template["normals"], persistent=False)
        self.register_buffer("faces", template["faces"], persistent=False)
        self.encoder = SkullEncoder()
        self.mapping = BoneFaceMapping(region_branch=region_branch)
        self.decoder = FaceDecoder(template["spiral_indices"])

    def forward(self, skull, mapping):
        h = self.encoder(skull)
        z = self.mapping(h, skull, mapping, self.template_vertices, self.template_normals)
        displacement = self.decoder(z)
        return self.template_vertices + displacement, displacement


def smoke_test(case):
    """用真实位移作一次梯度检查，标签只参与前向之后的比较。"""
    if __package__:
        from .dataset import SkullFaceDataset, make_loader
    else:
        from dataset import SkullFaceDataset, make_loader

    torch.manual_seed(cfg.SEED)
    device = cfg.DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = SkullFaceDataset([case], supervised=True)
    sample = next(iter(make_loader(dataset)))
    skull = {k: v.to(device) for k, v in sample["skull"].items()}
    mapping = {k: v.to(device) for k, v in sample["mapping"].items()}
    model = Skull2FaceNet(dataset.template).to(device)
    model.train()
    vertices, displacement = model(skull, mapping)
    target = sample["labels"]["displacement"].to(device)
    if (vertices.shape != target.shape or displacement.shape != target.shape
            or not torch.isfinite(vertices).all() or not torch.isfinite(displacement).all()):
        raise ValueError("输出维度或数值异常")
    torch.testing.assert_close(vertices - model.template_vertices, displacement, rtol=0, atol=1e-6)
    # 仅作梯度测试，1 mm 转折点。正式组合损失在训练阶段定义。
    loss = F.smooth_l1_loss(displacement * cfg.SCALE_MM, target * cfg.SCALE_MM, beta=1.0)
    loss.backward()
    print(f"{sample['case_id']} | {device} | V1 KNN-{cfg.KNN_K}")
    print(f"模板 {len(vertices)} 点，{len(model.faces)} 面，位移 {list(displacement.shape)}")
    for name, module in model.named_children():
        params = [p for p in module.parameters() if p.requires_grad]
        if any(p.grad is None for p in params):
            raise RuntimeError(f"{name} 存在未连接梯度的参数")
        norm = torch.stack([p.grad.norm() for p in params]).norm().item()
        if not 0 < norm < float("inf"):
            raise RuntimeError(f"{name} 梯度异常")
        print(f"{name}: {sum(p.numel() for p in params):,} 个参数，梯度范数 {norm:.6g}")
    print("前向与反向检查通过，未执行优化器更新。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="完整网络单病例只读测试")
    parser.add_argument("case", help="已完成预处理的病例编号，例如 001")
    with torch.sparse.check_sparse_tensor_invariants():
        smoke_test(parser.parse_args().case)
