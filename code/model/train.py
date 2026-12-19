r"""V1 多病例训练。--check 只检查输入，--resume [目录] 从 last.pt 恢复。

单例过拟合仍可运行 code\.venv\Scripts\python.exe -B code/model/train.py --overfit 001
默认启用 Huber + Normal + Edge + Laplacian，与 --laplacian 一致。
用 --huber-only 或 --geometry 复现实验 A 或 B，分别使用独立输出目录。
仅单例模式每轮更新一次，关闭 Dropout，按更新后的总损失选择最佳轮次。
"""
import argparse
from datetime import datetime
from itertools import count
import json
import math
from pathlib import Path
import re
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
    from . import evaluate as ev
    from .dataset import SkullFaceDataset
    from .loss import GeometryLoss, LaplacianLoss, displacement_huber
    from .network import Skull2FaceNet
    from .preprocess import case_name, load_template
    from .training_progress import TrainingProgress
else:
    import config as cfg
    import evaluate as ev
    from dataset import SkullFaceDataset
    from loss import GeometryLoss, LaplacianLoss, displacement_huber
    from network import Skull2FaceNet
    from preprocess import case_name, load_template
    from training_progress import TrainingProgress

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


def overfit(case, epochs, lr, folder, *, mode=cfg.DEFAULT_LOSS, device=cfg.DEVICE):
    milestones = {e for e in (1, 50, 100, 200, epochs) if e <= epochs}
    files = {e: folder / f"epoch_{e:03d}.stl" for e in milestones}
    best_path = folder / "predicted_face.stl"
    for path in [*files.values(), best_path]:
        if path.exists():
            raise FileExistsError(f"{path} 已存在。如需另做实验，请用 --output 指定新目录。")

    torch.manual_seed(cfg.SEED)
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


SELECT = {"assd": "common_assd_mm", "central": "central_assd_mm", "vertex": "mpve_mm"}


def make_model(template, device, dropout):
    net = Skull2FaceNet(template)
    # 上游 DiffusionNet 构造器只接收布尔开关，构造后只改对应分支的概率。
    for branch, p in ((net.encoder, dropout), (net.mapping, cfg.MAPPING_DROPOUT)):
        for layer in branch.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = p
    return net.to(device)


def balanced_groups(n, limit):
    """每轮重新洗牌后均衡分组。70 例按 16×4 + 2×3 更新。"""
    count = math.ceil(n / limit)
    size, extra = divmod(n, count)
    return [size + (i < extra) for i in range(count)]


def init_worker(_worker_id):
    # Windows spawn 会重新导入配置，子进程也应读取服务器数据根目录。
    cfg.use_prepared_data()


def forward(net, item):
    device = net.faces.device
    skull, mapping = ({k: v.to(device) for k, v in item[key].items()}
                      for key in ("skull", "mapping"))
    return net(skull, mapping)


def loss_terms(net, item, edges, mode):
    vertices, displacement = forward(net, item)
    criterion = TrainingLoss(item["labels"], net.faces, edges, mode)
    loss, terms = criterion(vertices, displacement)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{item['case_id']} 损失非有限")
    return vertices, loss, {"loss": loss.item(), **{key: x.item() for key, x in terms.items()}}


def train_epoch(net, loader, optimizer, options, progress=None):
    net.train()
    rows, norms = [], []
    iterator = iter(loader)
    edges = loader.dataset.template["edges"].to(net.faces.device)
    for size in balanced_groups(len(loader.dataset), options["accumulation"]):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(size):
            item = next(iterator)
            if progress is not None:
                progress.train_case(item["case_id"])
            vertices, loss, terms = loss_terms(net, item, edges, options["mode"])
            (loss / size).backward()
            target = item["labels"]["fitted_vertices"].to(net.faces.device)
            terms["mpve_mm"] = torch.linalg.vector_norm(
                (vertices.detach() - target) * cfg.SCALE_MM, dim=1).mean().item()
            rows.append(terms)
            if progress is not None:
                progress.train_done(terms)
            del vertices, loss
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), options["clip"], error_if_nonfinite=True)
        norms.append(norm.item())
        optimizer.step()
    return dict(**ev.average(rows), grad_mean=float(np.mean(norms)), grad_max=max(norms),
                updates=len(norms), clipped=sum(x > options["clip"] for x in norms))


def training_mean(cases):
    # 只用训练集同拓扑标签，不需要读取测试集或计算颅骨特征。
    labels = []
    for case in cases:
        with np.load(cfg.LABELS / case / "face.npz", allow_pickle=False) as a:
            if a["case_id"].item() != case or a["template_hash"].item() != cfg.TEMPLATE_HASH:
                raise ValueError(f"{case} 平均脸标签与模板不一致")
            labels.append(a["vertices"].astype(np.float64))
    mean = np.mean(labels, axis=0)
    return mean, float(np.linalg.norm(np.stack(labels) - mean, axis=2).mean())


@torch.no_grad()
def validate(net, dataset, evaluator, mode, *, export=None, epoch=0, previews=False, progress=None):
    net.eval()
    edges = dataset.template["edges"].to(net.faces.device)
    rows, predictions = [], {}
    for idx, item in enumerate(dataset):
        case = item["case_id"]
        if progress is not None:
            progress.val_case(case)
        vertices, _, terms = loss_terms(net, item, edges, mode)
        predictions[case] = ev.to_mm(vertices)
        fitted = ev.to_mm(item["labels"]["fitted_vertices"])
        row = evaluator.score(case, predictions[case], fitted)
        rows.append({**row, **terms})
        if export is not None and (not previews or idx < 3):
            path = export / f"{case}_predicted_face.stl"
            # 断电后允许重放同一轮。仅复用本次运行中相同内容的 STL。
            if path.exists():
                expected = stl_bytes(predictions[case], evaluator.faces, f"V1 {mode} {case} epoch {epoch}")
                if path.read_bytes() != expected:
                    raise FileExistsError(f"已有不同内容的预测文件 {path}")
            else:
                export_stl(path, vertices, evaluator.faces, case, epoch, mode)
        if progress is not None:
            progress.val_done(row["common_assd_mm"])
    return rows, predictions


def baselines(queries, evaluator, folder, mean_face):
    template = load_template()[0].astype(float)
    summary = {}
    for label, vertices in (("template", template), ("mean_face", mean_face)):
        rows = []
        for case in queries:
            with np.load(cfg.LABELS / case / "face.npz", allow_pickle=False) as a:
                rows.append(evaluator.score(case, vertices, a["vertices"], check_mesh=False))
        ev.write_csv(folder / f"{label}.csv", rows)
        summary[label] = ev.average(rows)
    return summary


def update_selection(state, scores, epoch):
    """严格最低值选模。早停阈值单独维护，避免微小波动不断重置耐心值。"""
    improved = []
    for name, metric in SELECT.items():
        value = scores[metric]
        if not math.isfinite(value):
            raise FloatingPointError(f"{metric} 非有限")
        if value < state["best"].get(name, {}).get("value", math.inf):
            state["best"][name] = {"value": value, "epoch": epoch}
            improved.append(name)
    if scores[SELECT["assd"]] < state["anchor"] - cfg.MIN_DELTA_MM:
        state.update(anchor=scores[SELECT["assd"]], stale=0)
    else:
        state["stale"] += 1
    return improved


def end_decision(history, stale, limit, patience, baseline):
    """达到上限也不会自动延长。以训练平均脸作参照，避免臆设绝对合格阈值。"""
    epoch = history[-1]["epoch"]
    if stale < patience and epoch < limit:
        return None
    w = cfg.TREND_WINDOW
    values = np.array([r["val_common_assd_mm"] for r in history])
    best = min(history, key=lambda r: r["val_common_assd_mm"])
    delta = float(values[-2*w:-w].mean() - values[-w:].mean()) if len(values) >= 2*w else None
    recent = stale < w and delta is not None and delta > cfg.MIN_DELTA_MM
    stop = stale >= patience
    if stop:
        reason = "early_stop"
        advice = f"验证集连续 {stale} 轮没有明显改善，使用最佳验证权重。"
    elif recent:
        reason = "limit_improving"
        advice = "到达上限，近期验证误差仍在下降。可评估提高 --epochs 后续训。"
    else:
        reason = "limit"
        advice = "到达上限，近期没有持续改善的充分证据。使用最佳验证权重。"
    no_gain = best["val_common_assd_mm"] >= baseline["mean_face"]["common_assd_mm"]
    if no_gain and best["train_mpve_mm"] >= baseline["train_mean_mpve_mm"]:
        advice += " 选定轮次的训练 MPVE 和验证 ASSD 均未优于平均脸。检查拟合、优化和骨面特征传递。"
    elif no_gain:
        advice += " 验证 ASSD 未优于平均脸，需检查泛化能力。"
    return dict(reason=reason, stopped_epoch=epoch, stale_epochs=stale,
                trend_window=w, recent_improvement_mm=delta, advice=advice)


def save_checkpoint(path, value):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def new_run_folder(started_at):
    """按首次启动的本地日期独占新目录，同日多次启动时不覆盖已有结果。"""
    stem = started_at.strftime("model%Y%m%d")
    for index in count(1):
        folder = cfg.TRAIN_MODEL / (stem if index == 1 else f"{stem}_{index:02d}")
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return folder


def latest_run(checkpoint):
    choices = [d for d in cfg.TRAIN_MODEL.glob("model*")
               if re.fullmatch(r"model[0-9]{8}(?:_[0-9]+)?", d.name)
               and (d / checkpoint).is_file()]
    if not choices:
        raise FileNotFoundError(f"未找到含 {checkpoint} 的正式实验目录，请指定实验目录")
    return max(choices, key=lambda d: ((d / checkpoint).stat().st_mtime_ns, d.name))


def read_checkpoint(folder, name, split):
    snapshot = torch.load(folder / name, map_location="cpu", weights_only=True)
    if snapshot["split"] != split or snapshot["geometry"] != ev.geometry_settings():
        raise ValueError("划分、模板、预处理或评估参数与检查点不符")
    return snapshot


def plot_history(folder, history):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 8), constrained_layout=True)
    panels = fig.subplots(2, 2).ravel()
    groups = [
        ("Loss", ["train_loss", "val_loss"]),
        ("Validation ASSD (mm)", ["val_common_assd_mm", "val_central_assd_mm", "val_full_assd_mm"]),
        ("MPVE (mm)", ["train_mpve_mm", "val_mpve_mm"]),
        ("Learning rate", ["lr"]),
    ]
    for ax, (title, fields) in zip(panels, groups):
        for k in fields:
            ax.plot([r["epoch"] for r in history], [r[k] for r in history], label=k)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(folder / "curves.png", dpi=130)


def settings(args, saved=None):
    defaults = dict(mode=cfg.DEFAULT_LOSS, lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY,
                    accumulation=cfg.ACCUMULATION, dropout=cfg.ENCODER_DROPOUT, seed=cfg.SEED,
                    clip=cfg.CLIP_NORM, patience=cfg.EARLY_STOP, scheduler="plateau")
    options = {k: getattr(args, k) if getattr(args, k) is not None else
               (saved or defaults)[k] for k in defaults}
    options.update(mapping_dropout=cfg.MAPPING_DROPOUT, optimizer="AdamW",
                   loss_weights=[1., cfg.NORMAL_WEIGHT, cfg.EDGE_WEIGHT, cfg.LAPLACIAN_WEIGHT],
                   min_lr=cfg.MIN_LR, lr_patience=cfg.LR_PATIENCE, factor=cfg.LR_FACTOR,
                   cooldown=cfg.LR_COOLDOWN, min_delta=cfg.MIN_DELTA_MM)
    if saved is not None and saved != options:
        raise ValueError("续训不能改变超参数，请使用新实验目录")
    if (not all(math.isfinite(options[k]) for k in ("lr", "weight_decay", "dropout", "clip"))
            or options["lr"] < cfg.MIN_LR or options["weight_decay"] < 0 or options["clip"] <= 0
            or not 0 <= options["dropout"] < 1 or options["patience"] < 1
            or not 1 <= options["accumulation"] <= cfg.SPLIT_COUNTS["train"]
            or not 0 <= options["seed"] < 2**32):
        raise ValueError("学习率、权重衰减、Dropout、梯度、早停或种子超出有效范围")
    return options


def run_multi(args):
    split = ev.load_split(args.split)
    train_ids, val_ids = split["train"], split["val"]
    resume = None
    if args.resume is not None:
        folder = args.resume or args.output or latest_run("last.pt")
        resume = read_checkpoint(folder, "last.pt", split)
    else:
        folder = args.output
    options = settings(args, resume["options"] if resume else None)
    limit = args.epochs or (resume["limit"] if resume else cfg.EPOCHS)
    print(f"训练 {len(train_ids)}，验证 {len(val_ids)}，上限 {limit} 轮，"
          f"Encoder Dropout {options['dropout']}，每轮更新 "
          f"{len(balanced_groups(len(train_ids), options['accumulation']))} 次")
    ev.check_files(train_ids + val_ids, val_ids)
    if args.check:
        print("预检通过，未创建实验或启动训练。")
        return
    if resume:
        if limit < resume["limit"]:
            raise ValueError("不能降低已有实验的轮数上限")
        if limit != resume["limit"] and options["scheduler"] == "cosine":
            raise ValueError("余弦调度按原周期恢复，不支持修改上限")
        if limit > resume["limit"] and resume["state"]["stale"] >= options["patience"]:
            raise ValueError("该实验已早停，不再自动续训")
        report_path = folder / "summary.json"
        if report_path.is_file():
            completed = json.loads(report_path.read_text(encoding="utf-8"))
            if completed["stopped_epoch"] == resume["epoch"] and (
                    resume["epoch"] >= limit or completed["reason"] == "early_stop"):
                print(f"已完成 {resume['epoch']} 轮。可查看 {report_path}")
                return
    elif folder is not None and folder.exists():
        raise FileExistsError(f"{folder} 已存在。请指定新目录或 --resume")
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise ValueError("使用 --tensorboard 前需安装 tensorboard") from error
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(options["seed"])
    generator = torch.Generator().manual_seed(options["seed"])
    training = SkullFaceDataset(train_ids, supervised=True)
    validation = SkullFaceDataset(val_ids, supervised=True)
    loader = torch.utils.data.DataLoader(training, batch_size=None, shuffle=True,
                                         generator=generator, num_workers=args.workers,
                                         worker_init_fn=init_worker)
    net = make_model(training.template, device, options["dropout"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    if options["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE, min_lr=cfg.MIN_LR,
            threshold=cfg.MIN_DELTA_MM, threshold_mode="abs", cooldown=cfg.LR_COOLDOWN)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=limit, eta_min=cfg.MIN_LR)
    evaluator = ev.Evaluator(training.template)
    meta = dict(options=options, split=split, geometry=ev.geometry_settings(), limit=limit)
    if resume:
        meta["started_at"] = resume["started_at"]
        history, state, baseline = resume["history"], resume["state"], resume["baseline"]
        net.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        generator.set_state(resume["generator"])
        torch.set_rng_state(resume["torch_rng"])
        if net.faces.is_cuda and resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], net.faces.device)
        meta["mean_face_mm"] = resume["mean_face_mm"]
        # last.pt 也保留选定权重，恢复断电前尚未写完的最佳文件。
        for name, record in state["best"].items():
            save_checkpoint(folder / f"best_{name}.pt", {**meta, **record, "metric": SELECT[name]})
        del resume
    else:
        started_at = datetime.now().astimezone()
        meta["started_at"] = started_at.isoformat(timespec="seconds")
        if folder is None:
            folder = new_run_folder(started_at)
        else:
            folder.mkdir(parents=True, exist_ok=False)
        (folder / "validation").mkdir()
        history = []
        state = dict(best={}, anchor=math.inf, stale=0)
        ev.write_json(folder / "split.json", split)
        print(f"实验目录 {folder}，正在计算验证集的模板和训练平均脸基线", flush=True)
        mean_face, train_mpve = training_mean(train_ids)
        baseline = baselines(val_ids, evaluator, folder, mean_face)
        meta["mean_face_mm"] = torch.from_numpy(mean_face)
        baseline["train_mean_mpve_mm"] = train_mpve
        ev.write_json(folder / "baselines.json", baseline)
    ev.write_json(folder / "config.json", {k: v for k, v in meta.items() if k != "mean_face_mm"})
    progress = TrainingProgress(limit, len(training), len(validation), history, enabled=not args.no_progress)
    writer = SummaryWriter(str(folder / "tensorboard"), purge_step=len(history)+1) if args.tensorboard else None
    try:
        for epoch in range(len(history)+1, limit+1):
            if state["stale"] >= options["patience"]:
                break
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            preview = folder / "preview" / f"epoch_{epoch:03d}" if epoch == 1 or epoch % cfg.SAVE_EVERY == 0 else None
            with progress.epoch(epoch, lr):
                train = train_epoch(net, loader, optimizer, options, progress=progress)
                rows, _ = validate(net, validation, evaluator, options["mode"], export=preview,
                                   previews=True, epoch=epoch, progress=progress)
            val = ev.average(rows)
            score = val[SELECT["assd"]]
            improved = update_selection(state, val, epoch)
            if options["scheduler"] == "plateau":
                scheduler.step(score)
            else:
                scheduler.step()
            record = dict(epoch=epoch, lr=lr, seconds=perf_counter()-start, stale=state["stale"])
            for prefix, values in (("train", train), ("val", val)):
                record.update({f"{prefix}_{k}": value for k, value in values.items()})
            history.append(record)
            if improved:
                weights = {key: t.detach().cpu().clone() for key, t in net.state_dict().items()}
                for name in improved:
                    state["best"][name]["model"] = weights
            checkpoint = dict(**meta, epoch=epoch, model=net.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict(), generator=generator.get_state(),
                              torch_rng=torch.get_rng_state(), history=history, state=state, baseline=baseline,
                              cuda_rng=torch.cuda.get_rng_state(net.faces.device) if net.faces.is_cuda else None)
            ev.write_csv(folder / "validation" / f"epoch_{epoch:03d}.csv", rows)
            save_checkpoint(folder / "last.pt", checkpoint)
            for name in improved:
                save_checkpoint(folder / f"best_{name}.pt",
                                {**meta, **state["best"][name], "metric": SELECT[name]})
            ev.write_csv(folder / "history.csv", history)
            if epoch % cfg.SAVE_EVERY == 0:
                save_checkpoint(folder / f"epoch_{epoch:03d}.pt", checkpoint)
                plot_history(folder, history)
            if writer:
                for key, value in record.items():
                    writer.add_scalar(key, value, epoch)
            progress.report(record, train, val, state, options["patience"], improved,
                            optimizer.param_groups[0]["lr"])
    finally:
        if writer:
            writer.close()
    decision = end_decision(history, state["stale"], limit, options["patience"], baseline)
    print(decision["advice"], flush=True)
    best = state["best"]["assd"]
    net.load_state_dict(best["model"])
    final = folder / f"validation_best_{best['epoch']:03d}"
    final.mkdir(exist_ok=True)
    print("正在导出最佳模型的验证集预测并复核指标…", flush=True)
    rows, predictions = validate(net, validation, evaluator, options["mode"], export=final, epoch=best["epoch"])
    ev.write_csv(final / "metrics.csv", rows)
    ev.write_csv(folder / "history.csv", history)
    plot_history(folder, history)
    print("正在计算验证集交叉配对矩阵…", flush=True)
    summary = dict(**decision, started_at=meta["started_at"],
                   best={k: dict(epoch=v["epoch"], value=v["value"])
                                    for k, v in state["best"].items()},
                   validation=ev.average(rows), baseline=baseline, matching=evaluator.matching(predictions, final))
    ev.write_json(folder / "summary.json", summary)
    print(f"完成。主模型为第 {best['epoch']} 轮，{folder / 'best_assd.pt'}")


def main():
    cfg.use_prepared_data()
    parser = argparse.ArgumentParser(description="V1 多病例训练。单病例实验请显式指定 --overfit")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--overfit", type=case_name, metavar="001")
    action.add_argument("--resume", nargs="?", type=Path, const=False, metavar="RUN",
                        help="从实验目录的 last.pt 恢复，省略目录时使用最近的默认实验")
    modes = parser.add_mutually_exclusive_group()
    for flag, mode in (("--huber-only", "huber"), ("--geometry", "geometry"), ("--laplacian", "laplacian")):
        modes.add_argument(flag, dest="mode", action="store_const", const=mode)
    parser.add_argument("--check", action="store_true", help="只检查划分和所需文件，不训练、不写入")
    parser.add_argument("--split", type=Path, default=cfg.SPLIT)
    parser.add_argument("--epochs", type=int, help="总轮数上限，默认 500，续训默认沿用原值")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", default=cfg.DEVICE, help="auto、cpu 或 cuda:0 等")
    parser.add_argument("--output", type=Path, help="新实验目录或单例 STL 目录")
    parser.add_argument("--dropout", "--encoder-dropout", type=float, help="编码器失活概率，默认 0.3")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--accumulation", type=int, help="每次更新的最大病例数，默认 4")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--clip", type=float)
    parser.add_argument("--patience", type=int, help="早停耐心轮数，默认 40")
    parser.add_argument("--scheduler", choices=["plateau", "cosine"])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-progress", action="store_true", help="关闭多病例动态进度条，保留每轮指标")
    parser.add_argument("--tensorboard", action="store_true", help="可选，需要安装 tensorboard")
    args = parser.parse_args()
    if args.workers < 0 or (args.epochs is not None and args.epochs < 1):
        parser.error("workers 不能为负，轮数必须为正")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("学习率必须为正且有限")
    if args.resume and args.output:
        parser.error("--resume RUN 直接恢复原目录，不需要 --output")
    try:
        if args.overfit:
            if args.check:
                ev.check_files([args.overfit], [])
                print("单病例文件预检通过。")
                return
            if args.overfit == cfg.TEST_CASE:
                parser.error("patient_test 仅用于独立测试，不能用于单例拟合")
            mode = args.mode or cfg.DEFAULT_LOSS
            name = f"overfit_{args.overfit[-3:]}{LOSS_SUFFIX[mode]}"
            folder = args.output
            if folder is None:
                started_at = datetime.now().astimezone()
                run = new_run_folder(started_at)
                ev.write_json(run / "config.json", dict(started_at=started_at.isoformat(timespec="seconds"),
                              overfit=args.overfit, mode=mode, epochs=args.epochs or 500,
                              lr=args.lr or cfg.OVERFIT_LR))
                folder = run / name / "results"
            overfit(args.overfit, args.epochs or 500, args.lr or cfg.OVERFIT_LR, folder,
                    mode=mode, device=args.device)
        else:
            run_multi(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
