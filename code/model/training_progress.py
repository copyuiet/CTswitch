"""多病例训练的终端显示。计时仅覆盖训练与验证轮次。"""
from collections import deque
from contextlib import contextmanager, nullcontext
from time import perf_counter

from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


def duration(seconds):
    if seconds is None:
        return "估算中"
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def components(values):
    # 兼容只启用部分损失的实验。显示的是加权前各项，与 history.csv 一致。
    names = {"Huber": "Huber", "Normal": "Normal", "Edge_mm": "Edge", "Lap_mm2": "Laplacian"}
    return "  ".join(f"{label} {values[k]:.4f}" for k, label in names.items() if k in values)


class TrainingProgress:
    def __init__(self, limit, train_count, val_count, history, *, enabled=True, console=None):
        self.limit = limit
        self.train_count = train_count
        self.val_count = val_count
        self.console = console or Console()
        self.dynamic = enabled and self.console.is_interactive
        # 用完成轮次计时，续训时排除停机时间。保留副本以免重复计入正在写入的 history。
        self.recent = deque((r["seconds"] for r in history), maxlen=10)
        self.elapsed = sum(r["seconds"] for r in history)

    def remaining(self, completed, current_seconds=0):
        if completed >= self.limit:
            return 0
        if not self.recent:
            return None
        average = sum(self.recent) / len(self.recent)
        return (self.limit - completed - 1) * average + max(0, average - current_seconds)

    @contextmanager
    def epoch(self, number, lr):
        self.number = number
        self.lr = lr
        self.start = perf_counter()
        self.trained = self.validated = 0
        self.loss = {}
        self.assd_sum = 0.0
        self.status = "加载训练病例"
        live = (Live(get_renderable=self.render, console=self.console, transient=True,
                     refresh_per_second=4) if self.dynamic else nullcontext())
        with live:
            yield self
            if self.dynamic:
                live.refresh()

    def train_case(self, case):
        self.status = f"训练  {case}"

    def train_done(self, terms):
        self.loss = terms
        self.trained += 1

    def val_case(self, case):
        self.status = f"验证  {case}"

    def val_done(self, assd):
        self.assd_sum += assd
        self.validated += 1

    def render(self):
        seconds = perf_counter() - self.start
        complete = self.validated == self.val_count
        done = self.number if complete else self.number - 1
        eta = duration(self.remaining(done, 0 if complete else seconds))
        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column()
        grid.add_column(ratio=1)
        grid.add_column(justify="right")
        grid.add_column(justify="right")
        for label, value, total in (("总进度", done, self.limit),
                                    ("训练", self.trained, self.train_count),
                                    ("验证", self.validated, self.val_count)):
            bar = ProgressBar(total=total, completed=value, complete_style="cyan",
                              finished_style="green")
            grid.add_row(label, bar, f"{value}/{total}", f"{value/total:.1%}")
        lines = [
            Text(f"Epoch {self.number}/{self.limit}    {self.status}    LR {self.lr:g}", style="bold"),
            grid,
            Text(f"已用 {duration(self.elapsed + seconds)}    本轮 {duration(seconds)}    预计剩余 {eta}"),
        ]
        if self.loss:
            lines.append(Text(f"训练 Loss {self.loss['loss']:.5f}  {components(self.loss)}"))
        if self.validated:
            lines.append(Text(f"已验证病例平均共同区 ASSD {self.assd_sum / self.validated:.4f} mm"))
        return Group(*lines)

    def report(self, record, train, val, state, patience, improved, next_lr):
        """本轮检查点写入成功后打印永久摘要。日志重定向时也保留全部指标。"""
        epoch, seconds, lr = record["epoch"], record["seconds"], record["lr"]
        self.elapsed += seconds
        self.recent.append(seconds)
        stopped = state["stale"] >= patience
        eta = 0 if stopped else self.remaining(epoch)
        best = state["best"]["assd"]
        lines = [
            f"Epoch {epoch}/{self.limit} ({epoch/self.limit:.1%})  本轮 {seconds:.1f}s  "
            f"累计 {duration(self.elapsed)}  预计剩余 {duration(eta)}",
            f"训练 Loss {train['loss']:.6f}  {components(train)}",
            f"验证 Loss {val['loss']:.6f}  {components(val)}",
            f"验证 ASSD (mm)  共同区 {val['common_assd_mm']:.4f}  "
            f"中央 {val['central_assd_mm']:.4f}  全脸 {val['full_assd_mm']:.4f}",
            f"验证误差 (mm)  MPVE {val['mpve_mm']:.4f}  RMSE {val['rmse_mm']:.4f}  "
            f"共同区 P95 {val['p95_mm']:.4f}",
            "共同区覆盖率  " + "  ".join(f"{n} mm {val[f'within_{n}mm_pct']:.2f}%" for n in (1, 2, 5)),
            f"学习率 {lr:g}  梯度裁剪 {train['clipped']}/{train['updates']} 次  "
            f"最佳第 {best['epoch']} 轮 ({best['value']:.4f} mm)  未改善 {state['stale']}/{patience}",
        ]
        if next_lr != lr and not stopped and epoch < self.limit:
            lines.append(f"下一轮学习率 {next_lr:g}")
        if improved:
            lines.append("已更新 " + "、".join(f"best_{name}.pt" for name in improved))
        self.console.print("\n".join(lines) + "\n", markup=False, highlight=False)


def preview():
    """仅用虚构数字演示终端布局，不依赖 PyTorch、病例或权重。"""
    from time import sleep

    display = TrainingProgress(500, 70, 12, [{"seconds": 62.0}] * 9)
    display.console.print("进度预览 · 模拟数据，不进行训练")
    terms = dict(loss=1.2536, Huber=1.2400, Normal=0.0321, Edge_mm=0.1100, Lap_mm2=0.0200)
    with display.epoch(10, 0.0005):
        for i in range(70):
            display.train_case(f"demo_{i+1:03d}")
            if display.dynamic:
                sleep(0.04)
            display.train_done(terms)
        for i in range(12):
            display.val_case(f"demo_{i+1:03d}")
            if display.dynamic:
                sleep(0.2)
            display.val_done(1.95 - i * 0.02)
        if not display.dynamic:
            display.console.print(display.render())
    val = dict(terms, common_assd_mm=1.84, central_assd_mm=1.53, full_assd_mm=2.15,
               mpve_mm=3.12, rmse_mm=3.85, p95_mm=4.8, within_1mm_pct=42.1,
               within_2mm_pct=72.36, within_5mm_pct=96.2)
    state = dict(best={"assd": {"epoch": 9, "value": 1.80}}, stale=1)
    display.report(dict(epoch=10, seconds=62.0, lr=0.0005), dict(terms, clipped=6, updates=18),
                   val, state, 40, [], 0.0005)


if __name__ == "__main__":
    preview()
