"""本地工作流入口，依次检查每个步骤的返回值。"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(script, *args):
    command = [sys.executable, '-B', str(Path(__file__).parent / script), *args]
    status = subprocess.call(command)
    if status:
        sys.exit(status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='头骨到人脸：配准、SPARE 标签、训练和预测')
    parser.add_argument('action', choices=['prepare', 'labels', 'skull', 'train', 'predict'])
    parser.add_argument('args', nargs=argparse.REMAINDER, help='子命令参数，使用 子命令 --help 查看')
    options = parser.parse_args()
    action, args = options.action, options.args
    if action == 'prepare':
        run('prepare_case.py', *args)
    elif action == 'labels':
        labels = argparse.ArgumentParser(description='拟合高精度人脸并生成训练缓存')
        labels.add_argument('cases', nargs='+', metavar='001')
        labels.add_argument('--threads', type=int, default=6)
        selected = labels.parse_args(args)
        run('run_spare.py', '--threads', str(selected.threads), *selected.cases)
        run('model/preprocess.py', *selected.cases)
    elif action == 'skull':
        run('model/preprocess.py', '--skull-only', *args)
    else:
        run('face_model.py', action, *args)
