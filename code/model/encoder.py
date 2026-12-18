r"""逐顶点 DiffusionNet 头骨编码器。

只读自检：code\.venv\Scripts\python.exe -B code/model/encoder.py 001
"""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

if __package__:
    from . import config as cfg
else:
    import config as cfg

if str(cfg.DIFFUSION_SRC) not in sys.path:
    sys.path.insert(0, str(cfg.DIFFUSION_SRC))
import diffusion_net
import torch
from torch import nn

if Path(diffusion_net.__file__).resolve().parent != cfg.DIFFUSION_SRC / "diffusion_net":
    raise ImportError("请使用项目 third_party 中固定版本的 DiffusionNet")


class SkullEncoder(nn.Module):
    """单个头骨的 [N, 3] 坐标和法向 → [N, OUT_CHANNELS] 特征。"""

    def __init__(self, *, dropout=True):
        super().__init__()
        self.backbone = diffusion_net.layers.DiffusionNet(
            C_in=cfg.IN_CHANNELS, C_width=cfg.HIDDEN_DIM, C_out=cfg.OUT_CHANNELS,
            N_block=cfg.DIFFUSION_BLOCKS, outputs_at="vertices", last_activation=None,
            diffusion_method="spectral", with_gradient_features=True,
            with_gradient_rotations=True, dropout=dropout)

    def forward(self, skull):
        v, normals = skull["vertices"], skull["normals"]
        if v.ndim != 2 or v.shape[1] != 3 or normals.shape != v.shape:
            raise ValueError("编码器每次接收一个头骨的 [N,3] 坐标与法向")
        x = torch.cat((v, normals), dim=-1)
        return self.backbone(x, skull["mass"], L=skull["L"], evals=skull["evals"],
                             evecs=skull["evecs"], gradX=skull["gradX"], gradY=skull["gradY"])


def smoke_test(case):
    """用特征平方均值验证反向传播，不更新参数、不保存模型。"""
    if __package__:
        from .dataset import SkullFaceDataset, make_loader
    else:
        from dataset import SkullFaceDataset, make_loader

    device = cfg.DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.SEED)
    dataset = SkullFaceDataset([case], supervised=True)
    sample = next(iter(make_loader(dataset)))
    labels = sample["labels"]
    torch.testing.assert_close(dataset.template["vertices"] + labels["displacement"],
                               labels["fitted_vertices"], atol=1e-6, rtol=0)
    skull = {k: v.to(device) for k, v in sample["skull"].items()}
    model = SkullEncoder().to(device)
    h = model(skull)
    if h.shape != (len(skull["vertices"]), cfg.OUT_CHANNELS) or not torch.isfinite(h).all():
        raise ValueError("编码特征形状或数值异常")
    h.square().mean().backward()
    for name, p in model.named_parameters():
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
            raise ValueError(f"{name} 梯度缺失或非有限")
    norm = model.backbone.first_lin.weight.grad.norm().item()
    if norm == 0:
        raise ValueError("输入层梯度为零")
    print(f"{sample['case_id']} | {device} | {cfg.DIFFUSION_BLOCKS} 个扩散块")
    print(f"输入 [{len(h)}, {cfg.IN_CHANNELS}]，隐藏 {cfg.HIDDEN_DIM}，输出 {list(h.shape)}")
    print(f"可训练参数 {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"标签还原、前向及反向检查通过，输入层梯度范数 {norm:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单患者编码器自检")
    parser.add_argument("case", help="已完成预处理的病例，如 001")
    with torch.sparse.check_sparse_tensor_invariants():
        smoke_test(parser.parse_args().case)
