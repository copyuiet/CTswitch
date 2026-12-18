r"""V1 单患者过拟合，仅保存关键轮次的预测 STL。

在项目根目录运行 code\.venv\Scripts\python.exe -B code/model/train.py --overfit 001
默认启用 Huber + Normal + Edge + Laplacian，与 --laplacian 一致。
用 --huber-only 或 --geometry 复现实验 A 或 B，分别使用独立输出目录。
默认 500 次更新。每轮一例，关闭 Dropout，按更新后的总损失选择最佳轮次。
"""
import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

import numpy as np
import torch

if __package__:
    from . import config as cfg
    from .dataset import SkullFaceDataset
    from .loss import GeometryLoss, LaplacianLoss, displacement_huber
    from .network import Skull2FaceNet
    from .preprocess import case_name
else:
    import config as cfg
    from dataset import SkullFaceDataset
    from loss import GeometryLoss, LaplacianLoss, displacement_huber
    from network import Skull2FaceNet
    from preprocess import case_name

from build_template import stl_bytes

LOSS_SUFFIX = {"huber": "", "geometry": "_normal_edge", "laplacian": "_normal_edge_laplacian"}


class TrainingLoss:
    """按病例构建训练和验证共用的损失，监督数据仅来自 SPARE。"""

    def __init__(self, labels, faces, edges, mode=cfg.DEFAULT_LOSS):
        if mode not in LOSS_SUFFIX:
            raise ValueError(f"未知损失方案 {mode}")
        self.target = labels["displacement"].to(faces.device)
        self.geometry = self.laplacian = None
        self.label = "Huber"
        if mode in ("geometry", "laplacian"):
            fitted = labels["fitted_vertices"].to(faces.device)
            edges = edges.to(faces.device)
            self.geometry = GeometryLoss(fitted, faces, edges)
            self.label += "+Normal+Edge"
            if mode == "laplacian":
                self.laplacian = LaplacianLoss(fitted, edges)
                self.label += "+Laplacian"

    def __call__(self, vertices, displacement):
        loss = displacement_huber(displacement, self.target)
        terms = {"Huber": loss.detach()}
        if self.geometry is not None:
            normal, edge = self.geometry(vertices)
            loss = loss + cfg.NORMAL_WEIGHT * normal + cfg.EDGE_WEIGHT * edge
            terms.update(Normal=normal.detach(), Edge_mm=edge.detach())
        if self.laplacian is not None:
            lap = self.laplacian(vertices)
            loss = loss + cfg.LAPLACIAN_WEIGHT * lap
            terms["Lap_mm2"] = lap.detach()
        return loss, terms


def export_stl(path, vertices, faces, case, epoch, label):
    """反归一化到参考空间，不再做患者姿态变换或网格平滑。"""
    mm = vertices.detach().cpu().numpy().astype(np.float64) * cfg.SCALE_MM + cfg.ORIGIN_MM
    if not np.isfinite(mm).all():
        raise ValueError("预测顶点存在非有限值")
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        content = stl_bytes(mm, faces, f"V1 {label} {case} epoch {epoch}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def report(epoch, score, displacement, target, start, terms):
    error = torch.linalg.vector_norm((displacement.detach() - target) * cfg.SCALE_MM, dim=1)
    details = "  ".join(f"{k}={v.item():.7f}" for k, v in terms.items())
    print(f"{epoch:4d}  总损失={score:.7f}  {details}  平均={error.mean().item():.4f} mm  "
          f"RMSE={error.square().mean().sqrt().item():.4f} mm  "
          f"P95={torch.quantile(error, 0.95).item():.4f} mm  {perf_counter()-start:.1f}s", flush=True)


def overfit(case, epochs, lr, folder, *, mode=cfg.DEFAULT_LOSS):
    milestones = {e for e in (1, 50, 100, 200, epochs) if e <= epochs}
    files = {e: folder / f"epoch_{e:03d}.stl" for e in milestones}
    best_path = folder / "predicted_face.stl"
    for path in [*files.values(), best_path]:
        if path.exists():
            raise FileExistsError(f"{path} 已存在。如需另做实验，请用 --output 指定新目录。")

    torch.manual_seed(cfg.SEED)
    device = cfg.DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.sparse.check_sparse_tensor_invariants():
        dataset = SkullFaceDataset([case], supervised=True, load_surface=False)
        item = dataset[0]
    skull = {k: v.to(device) for k, v in item["skull"].items()}
    mapping = {k: v.to(device) for k, v in item["mapping"].items()}
    faces = dataset.template["faces"].numpy()
    model = Skull2FaceNet(dataset.template).to(device)
    criterion = TrainingLoss(item["labels"], model.faces, dataset.template["edges"], mode)
    label = criterion.label
    print(f"损失方案 {label}", flush=True)
    # 仅本次单例拟合关闭随机丢弃，全网参数均参与求导和优化。
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)
    print(f"{case} | {device} | Adam {lr:g} | Huber 转折点 1 mm | {epochs} 轮", flush=True)
    start = perf_counter()
    best_score, best_epoch, best_vertices = math.inf, None, None
    # 第 0 轮是随机初始化。每次前向既评估上次更新，也为下一次更新提供梯度。
    for epoch in range(epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(epoch < epochs):
            vertices, displacement = model(skull, mapping)
            loss, terms = criterion(vertices, displacement)
        score = loss.item()
        if not math.isfinite(score):
            raise FloatingPointError(f"第 {epoch} 轮损失异常")
        if epoch and score < best_score:
            best_score, best_epoch = score, epoch
            best_vertices = vertices.detach().clone()
        if epoch in files:
            export_stl(files[epoch], vertices, faces, case, epoch, label)
        if epoch % 25 == 0 or epoch in files:
            report(epoch, score, displacement, criterion.target, start, terms)
        if epoch == epochs:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()

    # 最佳轮次若已导出，直接复用，避免相同网格重复存放。
    if best_epoch in files:
        best_path = files[best_epoch]
    else:
        export_stl(best_path, best_vertices, faces, case, best_epoch, label)
    print(f"最佳轮次 {best_epoch}，总损失={best_score:.8f}，{best_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="V1 单病例过拟合，默认使用实验 C 的四项损失")
    parser.add_argument("--overfit", required=True, type=case_name, metavar="001")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--huber-only", dest="mode", action="store_const", const="huber",
                       help="实验 A：仅位移 Huber")
    modes.add_argument("--geometry", dest="mode", action="store_const", const="geometry",
                       help="实验 B：Huber + Normal + Edge")
    modes.add_argument("--laplacian", dest="mode", action="store_const", const="laplacian",
                       help="实验 C：Huber + Normal + Edge + Laplacian")
    parser.set_defaults(mode=cfg.DEFAULT_LOSS)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    parser.add_argument("--output", type=Path, help="可选的 STL 输出目录")
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("轮数与学习率必须为正数")
    suffix = LOSS_SUFFIX[args.mode]
    folder = args.output or cfg.ROOT / "experiments" / f"overfit_{args.overfit[-3:]}{suffix}" / "results"
    overfit(args.overfit, args.epochs, args.lr, folder, mode=args.mode)


if __name__ == "__main__":
    main()
