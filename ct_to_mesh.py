"""Segment a craniofacial CT and export skull and facial-surface STL models."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pydicom
import pyvista as pv
from pydicom.errors import InvalidDicomError
from scipy import ndimage
from totalsegmentator.config import set_config_key, setup_nnunet, setup_totalseg
from totalsegmentator.registry import get_task_classes


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CT = PROJECT_DIR.parent / "CT" / "三类CT"
TASK = "craniofacial_structures"
BONE_CLASSES = ("skull", "mandible", "teeth_upper", "teeth_lower")


def validate_input(path: Path) -> None:
    if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")):
        return
    if not path.is_dir():
        raise ValueError(f"请输入 DICOM 序列文件夹或 NIfTI 文件：{path}")

    series = set()
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        try:
            tags = pydicom.dcmread(
                file, stop_before_pixels=True, specific_tags=["SeriesInstanceUID", "Modality"]
            )
        except InvalidDicomError:
            continue
        if tags.get("SeriesInstanceUID"):
            series.add((tags.SeriesInstanceUID, tags.get("Modality")))
    if len(series) != 1 or next(iter(series))[1] != "CT":
        raise ValueError("输入文件夹应只包含一个 CT DICOM 序列。请在 Slicer 中选定序列或导出为 NIfTI。")


def segment_ct(path: Path, device: str):
    os.environ["TOTALSEG_HOME_DIR"] = str(PROJECT_DIR / ".totalsegmentator")
    setup_totalseg()
    set_config_key("send_usage_stats", False)
    set_config_key("statistics_disclaimer_shown", True)
    setup_nnunet()

    from totalsegmentator.nnunet import nnUNetPredictor
    from totalsegmentator.python_api import totalsegmentator

    def predict_sequentially(
        predictor, inputs, outputs, *, save_probabilities, overwrite, folder_with_segs_from_prev_stage, **_
    ):
        return predictor.predict_from_files_sequential(
            inputs,
            outputs,
            save_probabilities=save_probabilities,
            overwrite=overwrite,
            folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage,
        )

    # A single scan does not benefit from multiple Windows workers importing PyTorch.
    with patch.object(nnUNetPredictor, "predict_from_files", predict_sequentially):
        return totalsegmentator(path, task=TASK, device=device, ml=True, nr_thr_saving=1)


def surface_from_mask(mask: np.ndarray, affine: np.ndarray, *, fill_cavities=False) -> pv.PolyData:
    # Crop to the foreground and add background so the scan boundary is contoured too.
    limits = []
    for axis in range(3):
        other_axes = tuple(index for index in range(3) if index != axis)
        occupied = np.flatnonzero(mask.any(axis=other_axes))
        if not occupied.size:
            raise ValueError("分割掩膜为空，无法生成网格。")
        limits.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    volume = np.pad(mask[tuple(limits)], 1)
    if fill_cavities:
        volume = ndimage.binary_fill_holes(volume)

    origin = tuple(region.start - 1 for region in limits)
    grid = pv.ImageData(dimensions=volume.shape, origin=origin)
    grid.point_data["mask"] = volume.ravel(order="F").astype(np.uint8)
    surface = grid.contour([0.5], scalars="mask", method="flying_edges")
    # Map voxel centers to patient coordinates and retain spacing and scan orientation.
    surface.transform(affine, inplace=True)
    if np.linalg.det(affine[:3, :3]) < 0:
        surface = surface.flip_faces()
    return surface.clean()


def clip_face(surface: pv.PolyData, chin_z: float) -> pv.PolyData:
    # LPS: smaller Y is anterior and larger Z is superior. Keep the front and trim below the chin.
    anterior = surface.bounds.y_min
    posterior = surface.bounds.y_max
    cut_y = anterior + 0.55 * (posterior - anterior)
    return (
        surface.clip(normal=(0, 1, 0), origin=(0, cut_y, 0), invert=True)
        .clip(normal=(0, 0, 1), origin=(0, 0, chin_z - 5), invert=False)
        .triangulate()
        .clean()
    )


def smooth_face(surface: pv.PolyData) -> pv.PolyData:
    # Suppress residual slice steps on the skin while holding the clipped boundary fixed.
    return surface.smooth_taubin(
        n_iter=44, pass_band=0.045, normalize_coordinates=True, boundary_smoothing=False
    ).compute_normals()


def main() -> None:
    parser = argparse.ArgumentParser(description="将单个头面部 CT 转成头骨和面部外轮廓 STL。")
    parser.add_argument("ct", nargs="?", type=Path, default=DEFAULT_CT, help="DICOM 文件夹或 NIfTI 文件")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "mesh", help="STL 输出目录")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="推理设备")
    parser.add_argument("--full-head", action="store_true", help="保留完整头部外表面，包括后脑和颈部扫描范围")
    args = parser.parse_args()

    ct_path = args.ct.resolve()
    output_dir = args.output_dir.resolve()
    outputs = (output_dir / "skull.stl", output_dir / "face.stl")
    try:
        if any(path.exists() for path in outputs):
            raise FileExistsError("目标 STL 已存在。请用 --output-dir 指定另一个目录。")
        validate_input(ct_path)
        print(f"正在分割头面部 CT：{ct_path}", flush=True)
        result = segment_ct(ct_path, args.device)
        labels = np.asarray(result.dataobj)
        class_ids = {name: index for index, name in get_task_classes(TASK).items()}
        counts = np.bincount(labels.ravel(order="K"), minlength=max(class_ids.values()) + 1)
        required = (*BONE_CLASSES, "head")
        for name in required:
            print(f"  {name}: {counts[class_ids[name]]:,} 个体素", flush=True)
        missing = [name for name in ("skull", "head") if not counts[class_ids[name]]]
        if missing:
            raise ValueError(f"模型没有识别到必要的结构：{', '.join(missing)}。请检查扫描范围。")
        absent = [name for name in BONE_CLASSES if not counts[class_ids[name]]]
        if absent:
            print(f"提示：模型没有识别到 {', '.join(absent)}，头骨网格会保留其余已识别结构。")

        # NIfTI uses RAS. Slicer interprets STL coordinates without a space tag as LPS.
        lps_affine = np.diag([-1, -1, 1, 1]) @ result.affine
        smooth = {"n_iter": 16, "pass_band": 0.1, "normalize_coordinates": True}
        print("正在重建并平滑头骨网格。", flush=True)
        skull = surface_from_mask(np.isin(labels, [class_ids[name] for name in BONE_CLASSES]), lps_affine)
        skull = skull.smooth_taubin(**smooth).compute_normals()

        print("正在重建并平滑面部外轮廓。", flush=True)
        face = surface_from_mask(labels > 0, lps_affine, fill_cavities=True).extract_largest()
        face = face.smooth_taubin(**smooth)
        if not args.full_head:
            jaw = np.argwhere(labels == class_ids["mandible"])
            # If the jaw is outside the scan, retain the visible lower boundary.
            chin_z = float((jaw @ lps_affine[2, :3]).min() + lps_affine[2, 3]) if len(jaw) else face.bounds.z_min
            face = clip_face(face, chin_z)
        face = smooth_face(face)

        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".mesh-", dir=output_dir) as temporary_dir:
            staged = []
            for mesh, path in zip((skull, face), outputs, strict=True):
                if not mesh.n_cells or not mesh.is_all_triangles or not np.isfinite(mesh.points).all():
                    raise ValueError(f"生成的网格为空或包含无效几何：{path.name}")
                staged_path = Path(temporary_dir) / path.name
                mesh.save(staged_path)
                staged.append(staged_path)

            published = []
            try:
                for staged_path, path in zip(staged, outputs, strict=True):
                    if path.exists():
                        raise FileExistsError(f"目标 STL 已存在：{path}")
                    staged_path.rename(path)
                    published.append(path)
            except OSError:
                for path in published:
                    path.unlink()
                raise
        for mesh, path in zip((skull, face), outputs, strict=True):
            print(f"已保存 {path}（{mesh.n_cells:,} 个三角面）", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"处理失败：{error}\n")


if __name__ == "__main__":
    main()
