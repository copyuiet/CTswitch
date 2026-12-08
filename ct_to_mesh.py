"""Segment a craniofacial CT and export the skin and external bone surface."""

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

from craniofacial_surface import remove_skull_fragments, select_skull_surface


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CT = PROJECT_DIR.parent / "CT_test" / "三类CT"
DEFAULT_OUTPUT = PROJECT_DIR.parent / "mesh"
TASK = "craniofacial_structures"
BONE_CLASSES = ("skull", "mandible", "teeth_upper", "teeth_lower")
INITIAL_SMOOTHING = {"n_iter": 16, "pass_band": 0.1, "normalize_coordinates": True}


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


def face_crop_planes(surface: pv.PolyData, chin_z: float) -> tuple[float, float]:
    # LPS: smaller Y is anterior and larger Z is superior.
    anterior = surface.bounds.y_min
    posterior = surface.bounds.y_max
    return anterior + 0.55 * (posterior - anterior), chin_z - 5


def clip_anterior(surface: pv.PolyData, cut_y: float, cut_z: float) -> pv.PolyData:
    return (
        surface.clip(normal=(0, 1, 0), origin=(0, cut_y, 0), invert=True)
        .clip(normal=(0, 0, 1), origin=(0, 0, cut_z), invert=False)
        .triangulate()
        .clean()
    )


def clip_face(surface: pv.PolyData, chin_z: float) -> pv.PolyData:
    return clip_anterior(surface, *face_crop_planes(surface, chin_z))


def smooth_face(surface: pv.PolyData) -> pv.PolyData:
    # Suppress residual slice steps on the skin while holding the clipped boundary fixed.
    return surface.smooth_taubin(
        n_iter=44, pass_band=0.045, normalize_coordinates=True, boundary_smoothing=False
    ).compute_normals()


def build_meshes(labels: np.ndarray, lps_affine: np.ndarray, *, full_head=False):
    class_ids = {name: index for index, name in get_task_classes(TASK).items()}
    counts = np.bincount(labels.ravel(order="K"), minlength=max(class_ids.values()) + 1)
    for name in (*BONE_CLASSES, "head"):
        print(f"  {name}: {counts[class_ids[name]]:,} 个体素", flush=True)
    missing = [name for name in ("skull", "head") if not counts[class_ids[name]]]
    if missing:
        raise ValueError(f"模型没有识别到必要的结构：{', '.join(missing)}。请检查扫描范围。")
    absent = [name for name in BONE_CLASSES if not counts[class_ids[name]]]
    if absent:
        print(f"提示：模型没有识别到 {', '.join(absent)}，头骨网格会保留其余已识别结构。")

    print("正在重建并平滑原始头骨网格。", flush=True)
    bone_mask = np.isin(labels, [class_ids[name] for name in BONE_CLASSES])
    raw_skull = surface_from_mask(bone_mask, lps_affine).smooth_taubin(**INITIAL_SMOOTHING).compute_normals()
    del bone_mask

    print("正在重建面部外轮廓和完整头皮参考。", flush=True)
    head = surface_from_mask(labels > 0, lps_affine, fill_cavities=True).extract_largest()
    head = head.smooth_taubin(**INITIAL_SMOOTHING)
    skin = smooth_face(head)
    if full_head:
        face = skin
    else:
        jaw = np.argwhere(labels == class_ids["mandible"])
        chin_z = float((jaw @ lps_affine[2, :3]).min() + lps_affine[2, 3]) if len(jaw) else head.bounds.z_min
        cut_y, cut_z = face_crop_planes(head, chin_z)
        face = smooth_face(clip_anterior(head, cut_y, cut_z))
        # Match the final skin boundary after floating-point smoothing.
        cut_y, cut_z = face.bounds.y_max, face.bounds.z_min
        print(f"  共用裁剪面为 Y = {cut_y:.4f} mm、Z = {cut_z:.4f} mm。", flush=True)
    del head

    print("正在筛选头骨外层并恢复眼眶、鼻部和牙列。", flush=True)
    skull_surface = select_skull_surface(raw_skull, skin, labels, class_ids, lps_affine)
    if not full_head:
        skull_surface = clip_anterior(skull_surface, cut_y, cut_z)
    if not skull_surface.n_cells:
        raise ValueError("裁剪后骨面为空，请检查扫描范围。")
    skull_surface = remove_skull_fragments(skull_surface)
    return face, skull_surface, raw_skull


def main() -> None:
    parser = argparse.ArgumentParser(description="将单个头面部 CT 转成前脸皮肤和去内壁的头骨 STL。")
    parser.add_argument("ct", nargs="?", type=Path, default=DEFAULT_CT, help="DICOM 文件夹或 NIfTI 文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="STL 输出目录")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="推理设备")
    parser.add_argument("--full-head", action="store_true", help="保留完整头皮和去内壁的整头骨面")
    parser.add_argument("--save-raw-skull", action="store_true", help="额外保存含原始骨壁的 skull.stl")
    args = parser.parse_args()

    ct_path = args.ct.resolve()
    output_dir = args.output_dir.resolve()
    outputs = [output_dir / "face.stl", output_dir / "skull_surface.stl"]
    if args.save_raw_skull:
        outputs.append(output_dir / "skull.stl")
    try:
        if any(path.exists() for path in outputs):
            raise FileExistsError("目标 STL 已存在。请用 --output-dir 指定另一个目录。")
        validate_input(ct_path)
        print(f"正在分割头面部 CT：{ct_path}", flush=True)
        result = segment_ct(ct_path, args.device)
        labels = np.asarray(result.dataobj)
        # NIfTI uses RAS. Slicer interprets STL coordinates without a space tag as LPS.
        lps_affine = np.diag([-1, -1, 1, 1]) @ result.affine
        meshes = build_meshes(labels, lps_affine, full_head=args.full_head)[:len(outputs)]

        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".mesh-", dir=output_dir) as temporary_dir:
            staged = []
            for mesh, path in zip(meshes, outputs, strict=True):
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
        for mesh, path in zip(meshes, outputs, strict=True):
            print(f"已保存 {path}（{mesh.n_cells:,} 个三角面）", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"处理失败：{error}\n")


if __name__ == "__main__":
    main()
