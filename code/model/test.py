"""独立内部留出测试。只评估预先指定的主模型，不更新参数或选择轮次。"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np
import torch

if __package__:
    from . import config as cfg, evaluate as ev, train
else:
    import config as cfg
    import evaluate as ev
    import train


def score_summary(rows):
    """按病例等权汇总，同时保留原编号队列和单独测试病例的结果。"""
    numbered = [row for row in rows if row["case"] != cfg.TEST_CASE]
    special = [row for row in rows if row["case"] == cfg.TEST_CASE]
    if len(rows) != cfg.SPLIT_COUNTS["test"] or len(special) != 1:
        raise ValueError("测试结果应包含 9 例编号病例和 1 例 patient_test")

    def stats(group):
        result = {}
        for key in ("common_assd_mm", "central_assd_mm", "full_assd_mm", "mpve_mm", "rmse_mm"):
            values = [row[key] for row in group]
            result[key] = dict(std=float(np.std(values, ddof=1)), median=float(np.median(values)))
        return dict(cases=len(group), mean=ev.average(group), statistics=result)

    return dict(**stats(rows), numbered=stats(numbered), patient_test=special[0])


@torch.no_grad()
def evaluate_test(run, split, device, output, matching):
    snapshot = train.read_checkpoint(run, "best_assd.pt", split)
    if snapshot["metric"] != train.SELECT["assd"]:
        raise ValueError("主模型应按共同有效区域 ASSD 保存")
    cases = split["test"]
    ds = train.SkullFaceDataset(cases, supervised=True, load_surface=False)
    options = snapshot["options"]
    model = train.make_model(ds.template, device, options["dropout"])
    model.load_state_dict(snapshot["model"])
    evaluator = ev.Evaluator(ds.template)
    output.mkdir(parents=True, exist_ok=False)
    rows, predictions = train.validate(model, ds, evaluator, options["mode"],
                                       export=output, epoch=snapshot["epoch"])
    ev.write_csv(output / "metrics.csv", rows)
    # 复用训练时保存的平均脸，测试阶段无需训练集数据。
    mean_face = snapshot["mean_face_mm"].numpy()
    baseline = train.baselines(cases, evaluator, output, mean_face)
    summary = dict(epoch=snapshot["epoch"], checkpoint=str(run / "best_assd.pt"),
                   geometry=snapshot["geometry"], baseline=baseline, **score_summary(rows))
    if matching:
        summary["matching"] = evaluator.matching(predictions, output)
    ev.write_json(output / "summary.json", summary)
    print(f"共同区 ASSD（mm）  9 例编号平均 {summary['numbered']['mean']['common_assd_mm']:.4f}  "
          f"patient_test {summary['patient_test']['common_assd_mm']:.4f}  "
          f"10 例平均 {summary['mean']['common_assd_mm']:.4f}  {output}")


def main():
    cfg.use_prepared_data()
    parser = argparse.ArgumentParser(description="仅测试 best_assd.pt，默认选择最近完成的正式实验")
    parser.add_argument("--run", type=Path, help="包含 best_assd.pt 的正式实验目录")
    parser.add_argument("--output", type=Path, help="独立的新测试输出目录")
    parser.add_argument("--split", type=Path, default=cfg.SPLIT)
    parser.add_argument("--device", default=cfg.DEVICE)
    parser.add_argument("--matching", action="store_true", help="额外计算测试集交叉配对矩阵")
    parser.add_argument("--check", action="store_true", help="只读检查划分和测试输入文件")
    args = parser.parse_args()
    try:
        split = ev.load_split(args.split)
        ev.check_files(split["test"], split["test"])
        if args.check:
            if args.run:
                train.read_checkpoint(args.run, "best_assd.pt", split)
            print("测试文件预检通过。")
            return
        run = args.run or train.latest_run("summary.json")
        output = args.output or run / datetime.now().strftime("test_%Y%m%d_%H%M%S")
        device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        evaluate_test(run, split, device, output, args.matching)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
