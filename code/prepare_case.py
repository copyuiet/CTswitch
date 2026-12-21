"""读取简化头骨和高精度人脸，对两者应用同一个刚性变换。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import allocate
from model import config as cfg
from model.preprocess import case_name


def prepare(case, reference, skull_root, face_root):
    skull = skull_root / case / 'skull.stl'
    face = face_root / case / 'face.stl'
    bone_dir = cfg.ALIGNED / case
    face_dir = cfg.TARGETS / case
    if case == cfg.REFERENCE or bone_dir.exists() or face_dir.exists():
        raise FileExistsError(f'{case} 是参考病例或已有结果，请直接执行标签生成')
    records = allocate.read_stl(skull)
    matrix, metrics = allocate.register(records, case, reference)
    print(case, metrics, flush=True)
    if metrics['needs_review']:
        raise ValueError(f"请先复核配准 {metrics['reasons']}")
    with TemporaryDirectory(dir=cfg.ROOT) as temp:
        bone = Path(temp) / 'bone'
        skin = Path(temp) / 'skin'
        bone.mkdir()
        skin.mkdir()
        allocate.transform_stl(records, matrix, bone / 'skull.stl')
        allocate.transform_stl(allocate.read_stl(face), matrix, skin / 'face.stl')
        np.savetxt(bone / 'to_019.txt', matrix)
        (bone / 'registration.json').write_text(json.dumps(metrics, indent=2, default=float))
        bone_dir.parent.mkdir(exist_ok=True)
        face_dir.parent.mkdir(exist_ok=True)
        bone.rename(bone_dir)
        try:
            skin.rename(face_dir)
        except OSError:
            bone_dir.rename(bone)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=case_name, nargs='+')
    parser.add_argument('--skull-root', type=Path, default=cfg.ROOT.parent / 'meshdata_simplify',
                        help='包含 patient_XXX/skull.stl 的简化头骨目录')
    parser.add_argument('--face-root', type=Path, default=cfg.ROOT.parent / 'meshdata处理后',
                        help='包含 patient_XXX/face.stl 的高精度面部目录')
    args = parser.parse_args()
    ref = allocate.prepare_reference(allocate.read_stl(cfg.SIMPLIFIED / cfg.REFERENCE / 'skull.stl'))
    for name in args.cases:
        prepare(name, ref, args.skull_root, args.face_root)
