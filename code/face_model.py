"""在已配准至 019 的数据上训练，或只用头骨预测人脸。"""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from model import config as cfg
from model.dataset import SkullFaceDataset
from model.network import Skull2FaceNet
from model.preprocess import case_name, file_hash, bone_mesh, check_label, load_template
from model.train import TrainingLoss, export_stl


def configure(width, blocks):
    cfg.HIDDEN_DIM = cfg.OUT_CHANNELS = width
    cfg.DIFFUSION_BLOCKS = blocks


def check_inputs(case, supervised):
    _, _, info = bone_mesh(case)
    with np.load(cfg.CACHE / 'skull' / case / 'operators.npz') as ops:
        if ops['skull_sha256'].item() != info['skull_sha256']:
            raise ValueError(f'{case} 头骨已更换，请重建缓存')
    if not supervised:
        return
    check_label(case, *load_template()[:2])
    with np.load(cfg.LABELS / case / 'face.npz') as labels:
        if labels['target_sha256'].item() != file_hash(cfg.TARGETS / case / 'face.stl'):
            raise ValueError(f'{case} 标签对应的人脸已更换')


def forward(model, item):
    device = model.faces.device
    skull = {name: value.to(device) for name, value in item['skull'].items()}
    mapping = {name: value.to(device) for name, value in item['mapping'].items()}
    return model(skull, mapping)


@torch.no_grad()
def score_training_set(model, samples, edges):
    model.eval()
    scores = []
    for item in samples:
        criterion = TrainingLoss(item['labels'], model.faces, edges)
        vertices, delta = forward(model, item)
        score, _ = criterion(vertices, delta)
        error = torch.linalg.vector_norm(delta - criterion.target, dim=1)
        scores.append([score.item(), error.mean().item() * cfg.SCALE_MM])
    return np.mean(scores, axis=0).tolist()


def train(args):
    configure(args.width, args.blocks)
    data = SkullFaceDataset(args.cases)
    for case in data.cases:
        check_inputs(case, True)
    model = Skull2FaceNet(data.template).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    # 小批量实验常驻内存，大批量逐例读取。
    samples = list(data) if len(data) <= 4 else data
    args.out.mkdir(parents=True, exist_ok=False)
    best = math.inf
    with (args.out / 'history.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'loss', 'mean_vertex_mm'])
        for epoch in range(args.epochs + 1):
            if epoch:
                model.train(len(data) > 1)
                for i in torch.randperm(len(data)).tolist():
                    item = samples[i]
                    criterion = TrainingLoss(item['labels'], model.faces, data.template['edges'])
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = criterion(*forward(model, item))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                    optimizer.step()
                schedule.step()
            loss_value, mean = score_training_set(model, samples, data.template['edges'])
            if not math.isfinite(loss_value):
                raise ValueError('训练损失异常')
            writer.writerow([epoch, loss_value, mean])
            stream.flush()
            print(f'{epoch}/{args.epochs} loss={loss_value:.6f} mean={mean:.4f} mm', flush=True)
            if epoch and loss_value < best:
                best = loss_value
                checkpoint = dict(weights=model.state_dict(), template=cfg.TEMPLATE_HASH,
                                  width=args.width, blocks=args.blocks, epoch=epoch,
                                  cases=list(data.cases), loss=best, mean_mm=mean,
                                  seed=cfg.SEED, lr=args.lr, epochs=args.epochs)
                tmp = args.out / 'best.tmp'
                torch.save(checkpoint, tmp)
                tmp.replace(args.out / 'best.pt')


@torch.no_grad()
def predict(args):
    saved = torch.load(args.weights, map_location='cpu', weights_only=True)
    if saved['template'] != cfg.TEMPLATE_HASH:
        raise ValueError('模板与训练时不一致')
    configure(saved['width'], saved['blocks'])
    data = SkullFaceDataset(args.cases, supervised=False)
    model = Skull2FaceNet(data.template).to(args.device)
    model.load_state_dict(saved['weights'])
    model.eval()
    template = load_template()[0]
    faces = model.faces.cpu().numpy()
    if args.out.exists():
        raise FileExistsError(f'请指定新的预测目录，已有 {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 同一批次全部导出成功后才发布，失败后可直接重试。
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / 'results'
        for i, case in enumerate(data.cases):
            check_inputs(case, args.evaluate)
            vertices, delta = forward(model, data[i])
            folder = stage / case
            folder.mkdir(parents=True)
            export_stl(folder / 'prediction.stl', vertices, faces, case, saved['epoch'], 'prediction')
            mm = delta.cpu().numpy() * cfg.SCALE_MM
            np.savez_compressed(folder / 'prediction.npz', displacement=mm, faces=faces,
                                vertices=template + mm, template_hash=cfg.TEMPLATE_HASH,
                                case_id=case, unit='mm', coordinate_system='LPS')
            if args.evaluate:
                evaluate(case, mm, saved, folder)
        stage.rename(args.out)
    print(f'已导出 {len(data)} 例至 {args.out}')


def evaluate(case, mm, saved, folder):
    with np.load(cfg.LABELS / case / 'face.npz') as label:
        target = label['displacement']
    errors = np.linalg.norm(mm - target, axis=1)
    report = dict(case=case, trained_on=case in saved['cases'], epoch=saved['epoch'],
                  template_mean_mm=float(np.linalg.norm(target, axis=1).mean()),
                  prediction_mean_mm=float(errors.mean()), p95_mm=float(np.percentile(errors, 95)))
    print(report)
    (folder / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    fit = commands.add_parser('train')
    infer = commands.add_parser('predict')
    for command in (fit, infer):
        command.add_argument('cases', nargs='+', type=case_name)
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default=cfg.DEVICE)
    fit.add_argument('--width', type=int, default=32)
    fit.add_argument('--blocks', type=int, default=2)
    fit.add_argument('--epochs', type=int, default=50)
    fit.add_argument('--lr', type=float, default=0.002)
    infer.add_argument('--weights', type=Path, required=True)
    infer.add_argument('--evaluate', action='store_true')
    options = parser.parse_args()
    if options.device == 'auto':
        options.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if options.device == 'cuda' and not torch.cuda.is_available():
        parser.error('当前环境无法使用 CUDA，请选择 --device cpu')
    print(f'运行设备 {options.device}', flush=True)
    torch.set_num_threads(5)
    torch.manual_seed(cfg.SEED)
    if options.action == 'train':
        if min(options.epochs, options.blocks) < 1 or options.width < 2 or not 0 < options.lr < math.inf:
            parser.error('请检查轮数、网络通道数、扩散块数和学习率')
        train(options)
    else:
        predict(options)
