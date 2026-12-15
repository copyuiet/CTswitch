"""Convert a craniofacial CT to a cropped face and external skull in LPS mm."""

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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from totalsegmentator.config import set_config_key, setup_nnunet, setup_totalseg
from totalsegmentator.registry import get_task_classes
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_DIR.parent / "mesh_try"
OUTPUT_NAMES = ("face.stl", "skull_surface.stl")
TASK = "craniofacial_structures"
BONE_CLASSES = ("skull", "mandible", "teeth_upper", "teeth_lower")
INITIAL_SMOOTHING = {"n_iter": 16, "pass_band": 0.1, "normalize_coordinates": True}
PROTECTED = "facial_anatomy"
JAW_SKIN_MARGIN_MM = 18.0

# Transfer the orbital and nasal windows from the reference LPS frame to each scan.
REFERENCE_SKULL_BOUNDS = np.array([
    [-80.0983, -267.7116, -18.0657],
    [71.3516, -80.5212, 225.2648],
])
REFERENCE_SINUS_MIDPOINT = np.array([-5.03125, -224.28125, 82.0])
REFERENCE_SINUS_SEPARATION = 51.625
ORBIT_SIDES = ((-35, 117, -1), (30, 113, 1))


# CT input, segmentation, and surface reconstruction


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


def smooth_face(surface: pv.PolyData) -> pv.PolyData:
    # Suppress residual slice steps on the skin while holding the clipped boundary fixed.
    return surface.smooth_taubin(
        n_iter=44, pass_band=0.045, normalize_coordinates=True, boundary_smoothing=False
    ).compute_normals()


# Skin and jawline


def _trim_neck_by_distance(face: pv.PolyData, mandible: pv.PolyData, chin_z: float) -> pv.PolyData:
    """Fall back to a distance guard when a local jaw profile cannot be fitted."""
    # Work with the lower mandibular body in the same cropped LPS space as
    # the skin. The upper mandibular rami would otherwise protect rear tissue.
    jaw = mandible.clip(normal=(0, 1, 0), origin=(0, face.bounds.y_max, 0), invert=True)
    jaw = jaw.clip(normal=(0, 0, 1), origin=(0, 0, chin_z + 32.0), invert=True)
    if not jaw.n_cells:
        return face

    chin_band = jaw.points[:, 2] <= chin_z + 4.0
    if not chin_band.any():
        return face
    chin_y = float(np.median(jaw.points[chin_band, 1]))
    face_depth = face.bounds.y_max - chin_y
    y, z = face.points[:, 1:].T

    # The previous horizontal cut leaves a low shelf behind the jaw. Raise
    # the cutoff only as it approaches the posterior edge of the cropped face.
    posterior_start = chin_y + 0.55 * face_depth
    transition = np.clip((y - posterior_start) / 7.0, 0.0, 1.0)
    blend = transition**2 * (3.0 - 2.0 * transition)
    base = face.bounds.z_min - 0.9
    posterior_floor = base + (chin_z + 19.0 - base) * blend
    height_clearance = z - np.maximum(chin_z + 6.0, posterior_floor)

    # A vertex can be removed only below the cut and outside the jaw's
    # protection margin. Pass a signed field so VTK clips crossing triangles.
    near_cut = height_clearance < 2.0
    if not near_cut.any():
        return face
    _, closest = jaw.find_closest_cell(face.points[near_cut], return_closest_point=True)
    distance = np.linalg.norm(face.points[near_cut] - closest, axis=1)
    clearance = height_clearance.copy()
    clearance[near_cut] = np.maximum(clearance[near_cut], JAW_SKIN_MARGIN_MM - distance)
    if not np.any(clearance < 0):
        return face

    surface = face.copy(deep=True)
    surface.point_data['neck_clearance'] = clearance
    result = surface.clip_scalar(scalars='neck_clearance', value=0.0, invert=False).triangulate().clean()
    del result.point_data['neck_clearance']
    return result.compute_normals(split_vertices=False)


def trim_neck(face, jaw, chin_z):
    """Cut below a left/right lower-jaw envelope with a smooth rear transition."""
    body = jaw.points[(jaw.points[:, 2] <= chin_z + 29) & (jaw.points[:, 1] <= face.bounds.y_max + 6)]
    chin = body[body[:, 2] <= chin_z + 4]
    if len(chin) < 20:
        return _trim_neck_by_distance(face, jaw, chin_z)
    mid_x, chin_y = np.median(chin[:, :2], axis=0)
    z_bins = np.arange(chin_y + 5, face.bounds.y_max + 6, 2.0)
    if len(z_bins) < 4:
        return _trim_neck_by_distance(face, jaw, chin_z)
    x, y, z = face.points.T
    profiles = []
    for side in (-1, 1):
        half = body[(body[:, 0] - mid_x) * side >= -5]
        profile = np.full(len(z_bins), np.nan)
        for index, sample_y in enumerate(z_bins):
            nearby = half[np.abs(half[:, 1] - sample_y) <= 4.0, 2]
            if len(nearby) >= 12:
                profile[index] = np.quantile(nearby, 0.08)
        valid = np.isfinite(profile)
        if valid.sum() < 4:
            return _trim_neck_by_distance(face, jaw, chin_z)
        interpolated = np.interp(z_bins, z_bins[valid], profile[valid])
        profiles.append(ndimage.gaussian_filter1d(interpolated, 1.5))

    left, right = [np.interp(y, z_bins, profile) for profile in profiles]
    across = np.clip((x - mid_x + 12) / 24, 0, 1)
    jaw_floor = left * (1 - across) + right * across
    depth = face.bounds.y_max - chin_y
    progress = np.clip((y - chin_y) / max(depth, 1.0), 0, 1)
    blend = np.clip((progress - 0.18) / 0.44, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    # Back-of-jaw skin crosses into the neck even when its 3-D distance to
    # the jaw is small. Use the vertical clearance of the local jaw instead.
    allowance = np.interp(progress, [0.0, 0.45, 1.0], [7.0, 6.0, 3.5])
    baseline = face.bounds.z_min - 0.5
    posterior_floor = np.clip(jaw_floor - allowance, baseline, chin_z + 23.0)
    # Keep up to 3 mm more skin below the rear of the jaw. The existing
    # blend tapers the extra clearance to zero toward the chin.
    posterior_floor = np.maximum(baseline, posterior_floor - 3.0)
    face.point_data["neck_clearance"] = z - (baseline + blend * (posterior_floor - baseline))
    trimmed = face.clip_scalar(scalars="neck_clearance", value=0.0, invert=False).triangulate().clean()
    del trimmed.point_data["neck_clearance"]
    return trimmed.extract_largest().compute_normals(split_vertices=False)


# Bone visibility, anatomical labels, and mesh adjacency


def _world_voxels(mask, affine):
    return np.argwhere(mask) @ affine[:3, :3].T + affine[:3, 3]


def _anatomy_alignment(bone, sinuses):
    bounds = np.asarray(bone.bounds).reshape(3, 2).T
    scale = np.clip(np.ptp(bounds, axis=0) / np.ptp(REFERENCE_SKULL_BOUNDS, axis=0), 0.65, 1.55)
    middle = bounds.mean(axis=0)
    offset = middle - scale * REFERENCE_SKULL_BOUNDS.mean(axis=0)
    # The two maxillary sinuses anchor the midface more closely than extrema
    # from the cranial vault or a partly scanned lower jaw.
    right = sinuses[sinuses[:, 0] < middle[0]]
    left = sinuses[sinuses[:, 0] >= middle[0]]
    if min(len(right), len(left)) >= 50:
        anchors = np.stack([np.median(half, axis=0) for half in (right, left)])
        width_scale = (anchors[1, 0] - anchors[0, 0]) / REFERENCE_SINUS_SEPARATION
        if 0.65 <= width_scale <= 1.55:
            scale[0] = width_scale
            return anchors.mean(axis=0) - scale * REFERENCE_SINUS_MIDPOINT, scale
    print('  上颌窦双侧标志不足，使用头骨包围盒估计眼眶与鼻部保护区。', flush=True)
    return offset, scale


def _first_hits(locator, starts, ends):
    """Return original triangle IDs for a batch of finite ray segments."""
    intersect = locator.IntersectWithLine
    generic_cell = vtkGenericCell()
    parameter, sub_id, cell_id = reference(0.0), reference(0), reference(0)
    position, barycentric = [0.0] * 3, [0.0] * 3
    ids = np.full(len(starts), -1, dtype=np.int64)
    for index, (start, end) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
        if intersect(start, end, 1e-6, parameter, position, barycentric, sub_id, cell_id, generic_cell):
            ids[index] = cell_id.get()
    return ids


def _skin_visible_faces(locator, centers, normals, skin):
    distances, closest = cKDTree(skin.points).query(centers, workers=min(6, len(centers)))
    keep = np.zeros(len(centers), dtype=bool)
    skin_normals = skin.point_normals
    for first in range(0, len(centers), 100_000):
        batch = slice(first, first + 100_000)
        anchors = np.asarray(skin.points)[closest[batch]].astype(np.float64)
        direction = anchors - centers[batch]
        close = distances[batch] < 0.8
        direction[~close] /= distances[batch][~close, None]
        direction[close] = skin_normals[closest[batch][close]]
        # Bone and independently smoothed skin can meet at the scan boundary.
        anchors[close] = centers[batch][close] + 0.9 * direction[close]
        facing = np.einsum('ij,ij->i', normals[batch], direction) > 0.035
        candidate = np.flatnonzero(facing)
        intersection = _first_hits(
            locator,
            anchors[candidate] + 0.35 * direction[candidate],
            centers[batch][candidate] - 0.12 * direction[candidate],
        )
        keep[first + candidate] = intersection == first + candidate
    return keep


def _tooth_faces(centers, teeth):
    keep = np.zeros(len(centers), dtype=bool)
    if len(teeth):
        tolerance = 1.1  # Millimeters around the segmented upper and lower teeth.
        nearby = ((centers >= teeth.min(axis=0) - tolerance) & (centers <= teeth.max(axis=0) + tolerance)).all(axis=1)
        distance, _ = cKDTree(teeth).query(centers[nearby], distance_upper_bound=tolerance)
        keep[nearby] = np.isfinite(distance)
    return keep


def _edge_keys(faces, vertex_count):
    vertices = faces.astype(np.uint64)
    next_vertices = np.roll(vertices, -1, axis=1)
    bits = (vertex_count - 1).bit_length()
    return (np.minimum(vertices, next_vertices) << bits) | np.maximum(vertices, next_vertices)


def _triangle_subset(mesh, keep):
    faces = mesh.regular_faces[keep]
    points, remapped = np.unique(faces, return_inverse=True)
    return pv.PolyData.from_regular_faces(mesh.points[points], remapped.reshape(-1, 3))


def _edge_components(keys):
    """Label groups of triangles connected by shared edges."""
    edges = keys.ravel()
    order = np.argsort(edges, kind="stable")
    shared = np.diff(edges[order]) == 0
    row, col = order[:-1][shared] // 3, order[1:][shared] // 3
    graph = coo_matrix((np.ones(len(row), dtype=bool), (row, col)), shape=(len(keys), len(keys))).tocsr()
    return connected_components(graph, directed=False)


def remove_skull_fragments(mesh):
    """Remove detached patches outside the protected facial anatomy."""
    count, groups = _edge_components(_edge_keys(mesh.regular_faces, mesh.n_points))
    sizes = np.bincount(groups, minlength=count)
    retained = np.bincount(groups, weights=mesh.cell_data[PROTECTED], minlength=count) > 0
    retained[sizes.argmax()] = True
    keep = retained[groups]
    print(f'  清理 {(~retained).sum():,} 块孤立碎片，共 {(~keep).sum():,} 个三角面。', flush=True)
    return _triangle_subset(mesh, keep).compute_normals(split_vertices=False)


def nasal_window(coordinates):
    x, y, z = coordinates.T
    nasal_width = np.interp(z, [64, 75, 91, 112, 118], [10, 17, 15, 10, 7])
    nasal_depth = np.interp(z, [64, 80, 94, 108, 118], [-214, -207, -208, -222, -235])
    return (np.abs(x + 4) <= nasal_width) & (z >= 64) & (z <= 118) & (y <= nasal_depth)


def sample_voxels(volume, inverse, points):
    indices = points @ inverse[:3, :3].T + inverse[:3, 3]
    return ndimage.map_coordinates(volume, indices.T, order=0, mode="constant", cval=0)


def cranial_chamber(skull_mask, affine, bounds):
    """Locate the large enclosed cranial chamber on a coarse working grid."""
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    stride = np.maximum(1, np.rint(2.0 / spacing).astype(int))
    step_mm = stride * spacing
    # Pool native voxels so thin skull walls survive reduction to the working grid.
    coarse = ndimage.maximum_filter(skull_mask, size=tuple(stride))[
        tuple(slice(None, None, int(step)) for step in stride)
    ]
    radii = (10.0, 15.0, 20.0, 23.0)
    pad = int(np.ceil(radii[-1] / min(step_mm))) + 2
    coarse = np.pad(coarse, pad)
    grid = affine.copy()
    grid[:3, :3] *= stride
    grid[:3, 3] -= grid[:3, :3] @ np.full(3, pad)
    inverse = np.linalg.inv(grid)

    low, high = np.asarray(bounds).reshape(3, 2).T
    middle = (low + high) / 2
    grid_x, grid_y, grid_z = np.meshgrid(
        middle[0] + np.arange(-18, 19, 6), middle[1] + np.arange(-18, 19, 6),
        high[2] - (high[2] - low[2]) * np.linspace(0.18, 0.43, 9), indexing="ij",
    )
    anchors = np.column_stack((grid_x.ravel(), grid_y.ravel(), grid_z.ravel()))
    distance = ndimage.distance_transform_edt(~coarse, sampling=step_mm)
    for radius in radii:
        sealed = ndimage.distance_transform_edt(distance <= radius, sampling=step_mm) > radius
        enclosed = ndimage.binary_fill_holes(sealed) & ~sealed
        components, count = ndimage.label(enclosed)
        votes = np.bincount(sample_voxels(components, inverse, anchors), minlength=count + 1)
        votes[0] = 0
        chamber = votes.argmax()
        if votes[chamber] < len(anchors) / 3:
            continue
        interior = components == chamber
        volume_ml = np.count_nonzero(interior) * np.prod(step_mm) / 1000
        if volume_ml >= 80:
            print(f"  在 {radius:g} mm 闭运算尺度得到颅腔先验（约 {volume_ml:.0f} mL）。", flush=True)
            return interior, inverse
    print("  未找到可靠的封闭颅腔，跳过颅腔先验，继续按射线筛选。", flush=True)
    return np.zeros_like(coarse), inverse


def chamber_facing(centers, normals, labels, ids, inverse, chamber, chamber_inverse):
    # Vote along the outward normal, stopping as soon as another bone layer intervenes.
    chamber_support = np.zeros(len(centers), dtype=np.uint8)
    sinus_support = np.zeros_like(chamber_support)
    unobstructed = np.ones(len(centers), dtype=bool)
    for step, distance in enumerate((1.3, 2.2, 3.3, 4.8, 6.5)):
        probe = centers + distance * normals
        tissue = sample_voxels(labels, inverse, probe)
        blockers = ("mandible", "teeth_upper", "teeth_lower") if step == 0 else BONE_CLASSES
        unobstructed &= ~np.isin(tissue, [ids[name] for name in blockers])
        chamber_support += unobstructed & sample_voxels(chamber, chamber_inverse, probe)
        if step < 3:
            sinus_support += unobstructed & np.isin(tissue, [ids["sinus_maxillary"], ids["sinus_frontal"]])
    return chamber_support >= 2, sinus_support >= 2


def front_visible(locator, centers, normals, window):
    visible = np.zeros(len(centers), dtype=bool)
    # Oblique and inferior approaches can reach the rim and entrance of the nose.
    for aim in ((0, -1, 0), (-0.22, -1, 0), (0.22, -1, 0),
                (0, -1, 0.2), (0, -1, -0.28), (-0.18, -1, -0.24), (0.18, -1, -0.24),
                (-0.12, -1, -0.35), (0.12, -1, -0.35)):
        outward = np.asarray(aim) / np.linalg.norm(aim)
        ids = np.flatnonzero(window & ~visible)
        ids = ids[(normals[ids] @ outward) > 0.03]
        hits = _first_hits(locator, centers[ids] + 120 * outward, centers[ids] - 0.15 * outward)
        visible[ids] = hits == ids
    return visible


def medial_jaw(locator, centers, normals, inspected, labels, inverse, mandible_id, jaw, chin_z):
    inside = np.zeros(len(centers), dtype=bool)
    body = jaw.points[jaw.points[:, 2] <= chin_z + 30]
    if not len(body):
        return inside
    jaw_mid_x = (np.quantile(body[:, 0], 0.05) + np.quantile(body[:, 0], 0.95)) / 2
    rear_y = np.quantile(body[:, 1], 0.8)
    ids = np.flatnonzero(inspected & (centers[:, 2] <= chin_z + 30))
    points = centers[ids]
    outward = points - (jaw_mid_x, rear_y, 0)
    outward[:, 1] = np.minimum(outward[:, 1], 0.0)
    outward[:, 2] = 0
    outward /= np.maximum(np.linalg.norm(outward, axis=1)[:, None], 1.0)
    inward_facing = np.einsum("ij,ij->i", normals[ids], outward) < -0.30
    ids, outward = ids[inward_facing], outward[inward_facing]
    belongs_to_body = np.zeros(len(ids), dtype=bool)
    for distance in (0.7, 1.3, 2.1):
        belongs_to_body |= sample_voxels(labels, inverse, centers[ids] - distance * normals[ids]) == mandible_id
    ids, outward = ids[belongs_to_body], outward[belongs_to_body]
    hits = _first_hits(locator, centers[ids] + 50 * outward, centers[ids] - 0.15 * outward)
    hit_ids = np.flatnonzero((hits >= 0) & (hits != ids))
    outside_wall = hits[hit_ids]
    hit_body = sample_voxels(labels, inverse, centers[outside_wall] - 1.3 * normals[outside_wall]) == mandible_id
    inside[ids[hit_ids[hit_body]]] = True
    return inside


# Orbital walls and recovery of the upper orbital floor


def orbit_seeds(locator, labels, inverse, chamber, chamber_inverse, anchor, scale, head_id):
    # Search around the mid-orbit anchor for a bone-free point reachable from the opening.
    grid = np.meshgrid(np.arange(-9, 10, 3), [-6, -3, 0, 3, 6, 9], np.arange(-6, 7, 3))
    shifts = np.stack(grid, axis=-1).reshape(-1, 3)
    candidates = anchor + shifts * scale
    probes = np.vstack((np.zeros(3), np.eye(3) * 2, -np.eye(3) * 2))
    free = np.ones(len(candidates), dtype=bool)
    for probe in probes:
        free &= sample_voxels(labels, inverse, candidates + probe) == head_id
    free &= ~sample_voxels(chamber, chamber_inverse, candidates)
    starts = candidates + (0, -95, 0)
    free &= _first_hits(locator, starts, candidates) < 0
    candidates = candidates[free]
    if not len(candidates):
        return candidates

    # Sample several viewing positions to reach the floor, roof and sidewalls.
    preferences = np.array([[0, 0, 0], [-7, 0, 0], [7, 0, 0], [0, -6, 0], [0, 6, 0],
                            [0, 0, -5], [0, 0, 5], [-6, 5, -4], [6, 5, -4],
                            [-7, -3, -4], [7, -3, -4], [0, 9, -3]])
    aims = anchor + preferences * scale
    nearest = ((candidates[:, None] - aims) ** 2).sum(axis=2).argmin(axis=0)
    return candidates[np.unique(nearest)]


def clear_orbital_path(points, directions, distances, labels, inverse, head_id, sinuses, *, cranial_grid=None):
    """Check that a first-hit ray approached the bone through the orbital space."""
    head_support = np.zeros(len(points), dtype=np.uint8)
    sample_count = np.zeros_like(head_support)
    crosses_cavity = np.zeros(len(points), dtype=bool)
    for step in np.arange(1.25, 45.0, 1.25):
        active = np.flatnonzero((distances > step) & ~crosses_cavity)
        if not len(active):
            break
        probes = points[active] + step * directions[active]
        labels_on_ray = sample_voxels(labels, inverse, probes)
        sample_count[active] += 1
        head_support[active] += labels_on_ray == head_id
        crosses_cavity[active] |= np.isin(labels_on_ray, sinuses)
        if cranial_grid is not None:
            chamber, chamber_inverse = cranial_grid
            crosses_cavity[active] |= sample_voxels(chamber, chamber_inverse, probes)
    return ~crosses_cavity & (sample_count >= 3) & (head_support >= .9 * sample_count)


def confirmed_from_orbit(locator, centers, normals, candidates, seeds, labels, inverse, head_id, sinuses,
                         *, axis=2, direction_sign=1, minimum_component=.12, max_distance=45.0, cranial_grid=None):
    votes = np.zeros(len(candidates), dtype=np.uint8)
    for seed in seeds:
        active = np.flatnonzero(votes < 2)
        chosen = candidates[active]
        direction = seed - centers[chosen]
        distances = np.linalg.norm(direction, axis=1)
        direction /= np.maximum(distances[:, None], 1e-6)
        facing = (direction_sign * direction[:, axis] > minimum_component) & (distances <= max_distance)
        facing &= np.einsum('ij,ij->i', normals[chosen], direction) > .10
        active, chosen, direction, distances = active[facing], chosen[facing], direction[facing], distances[facing]
        points = centers[chosen]
        hit = _first_hits(locator, np.broadcast_to(seed, points.shape), points - .15 * direction) == chosen
        first = np.flatnonzero(hit)
        clear = clear_orbital_path(
            points[first], direction[first], distances[first], labels, inverse, head_id, sinuses,
            cranial_grid=cranial_grid,
        )
        votes[active[first[clear]]] += 1
    return candidates[votes >= 2]


def sinus_position(points, labels, inverse, maxillary_id):
    above = np.zeros(len(points), dtype=np.uint8)
    below = np.zeros_like(above)
    for distance in np.arange(.8, 9.61, .8):
        upward = sample_voxels(labels, inverse, points + (0, 0, distance))
        above += upward == maxillary_id
        if distance <= 5.6:
            downward = sample_voxels(labels, inverse, points - (0, 0, distance))
            below += downward == maxillary_id
    return above >= 2, below >= 2


def connected_orbital_faces(candidates, anchors, cavity_beyond_wall, centers, normals, triangles, point_count):
    if not len(candidates):
        return candidates
    keys = _edge_keys(triangles[candidates], point_count)
    supported = cavity_beyond_wall.copy()
    if len(anchors):
        anchor_keys = np.unique(_edge_keys(triangles[anchors], point_count))
        supported |= np.isin(keys, anchor_keys).any(axis=1)

        # Bridge small gaps only when both faces lie along the same local wall surface.
        distance, neighbor = cKDTree(centers[anchors]).query(centers[candidates])
        closest_anchor = anchors[neighbor]
        shift = centers[closest_anchor] - centers[candidates]
        normals_align = np.einsum('ij,ij->i', normals[closest_anchor], normals[candidates]) > .55
        plane_distance = np.abs(np.einsum('ij,ij->i', shift, normals[closest_anchor]))
        supported |= (distance <= 2.0) & normals_align & (plane_distance <= .85)

    _, components = _edge_components(keys)
    return candidates[np.isin(components, components[supported])]


def orbital_wall_cavities(points, axis, direction_sign, labels, inverse, sinus_ids, chamber, chamber_inverse):
    """Distinguish cavity evidence beyond the bone from a cavity between bone and orbit."""
    into_orbit = np.zeros(3)
    into_orbit[axis] = direction_sign
    near = np.zeros(len(points), dtype=np.uint8)
    far = np.zeros_like(near)
    for distance in (1.25, 2.5, 3.75, 5.0, 6.25, 7.5, 8.75):
        orbit_side = points + distance * into_orbit
        beyond_wall = points - distance * into_orbit
        near += sample_voxels(chamber, chamber_inverse, orbit_side) | np.isin(
            sample_voxels(labels, inverse, orbit_side), sinus_ids,
        )
        far += sample_voxels(chamber, chamber_inverse, beyond_wall)
    return near >= 2, far >= 2


def recover_orbital_wall(bone, locator, centers, normals, window, trusted, seeds,
                         labels, inverse, class_ids, chamber, chamber_inverse, *, axis, direction_sign):
    targets = np.flatnonzero(window & ~trusted)
    sinus_ids = [class_ids[name] for name in ("sinus_maxillary", "sinus_frontal")]
    candidates = confirmed_from_orbit(
        locator, centers, normals, targets, seeds, labels, inverse, class_ids["head"], sinus_ids,
        axis=axis, direction_sign=direction_sign, minimum_component=.10 if axis == 2 else .12,
        max_distance=43.0, cranial_grid=(chamber, chamber_inverse),
    )
    near_cavity, far_cavity = orbital_wall_cavities(
        centers[candidates], axis, direction_sign, labels, inverse, sinus_ids, chamber, chamber_inverse,
    )
    cranial_side, sinus_side = chamber_facing(
        centers[candidates], normals[candidates], labels, class_ids, inverse, chamber, chamber_inverse,
    )
    safe = ~(near_cavity | cranial_side | sinus_side)
    # Roof patches can be anchored by the cranial chamber just beyond the roof.
    # Wall patches at the sides must connect to previously verified orbital bone.
    cavity_anchor = far_cavity[safe] if axis == 2 else np.zeros(safe.sum(), dtype=bool)
    return connected_orbital_faces(
        candidates[safe], np.flatnonzero(window & trusted), cavity_anchor,
        centers, normals, bone.regular_faces, bone.n_points,
    )


def orbit_visible(bone, locator, centers, normals, local, offset, scale, labels, inverse,
                  chamber, chamber_inverse, class_ids):
    x, y, z = local.T
    depth = np.clip((y + 242) / 45, 0, 1)
    orbital_depth = (y >= -267) & (y <= -191)
    head_id = class_ids["head"]
    sinus_ids = [class_ids[name] for name in ("sinus_maxillary", "sinus_frontal")]
    restored = np.zeros(len(centers), dtype=bool)
    window = np.zeros_like(restored)
    frontal_window = np.zeros_like(restored)
    views = []

    # Select the main walls on both sides before using them to anchor the wider floor search.
    for cx, cz, side in ORBIT_SIDES:
        center = cx - side * 13 * depth
        side_window = (((x - center) / (27 - 13 * depth)) ** 2
                       + ((z - cz) / (25 - 10 * depth)) ** 2 <= 1)
        side_window &= orbital_depth
        window |= side_window
        aperture = ((x - cx) / 26) ** 2 + ((z - cz) / 22) ** 2 <= 1
        frontal_window |= aperture & orbital_depth
        anchor = np.array([cx - side * 3, -232, cz - 3]) * scale + offset
        seeds = orbit_seeds(locator, labels, inverse, chamber, chamber_inverse, anchor, scale, head_id)
        views.append(seeds)
        print(f"  眼眶（LPS X {'<' if side < 0 else '>'} 中线）使用 {len(seeds)} 个眶内视点。", flush=True)
        for seed in seeds:
            ids = np.flatnonzero(side_window & ~restored)
            direction = seed - centers[ids]
            distance = np.linalg.norm(direction, axis=1)
            direction /= np.maximum(distance[:, None], 1e-6)
            facing = (np.einsum("ij,ij->i", normals[ids], direction) > 0.03) & (distance <= 45)
            ids, direction = ids[facing], direction[facing]
            starts = np.broadcast_to(seed, centers[ids].shape)
            hits = _first_hits(locator, starts, centers[ids] - 0.15 * direction)
            restored[ids] = hits == ids

    for (cx, cz, side), seeds in zip(ORBIT_SIDES, views, strict=True):
        center = cx - side * 13 * depth
        footprint = (np.abs(x - center) <= 28 - 13 * depth) & (side * (x + 3) > 7)
        footprint &= orbital_depth & (z <= cz - 5) & (normals[:, 2] > .18)
        targets = np.flatnonzero(footprint & (z >= cz - 42) & ~restored)
        candidates = confirmed_from_orbit(locator, centers, normals, targets, seeds, labels, inverse, head_id, sinus_ids)
        sinus_above, sinus_below = sinus_position(centers[candidates], labels, inverse, sinus_ids[0])
        cranial_side, sinus_side = chamber_facing(
            centers[candidates], normals[candidates], labels, class_ids, inverse, chamber, chamber_inverse,
        )
        safe = ~(sinus_above | cranial_side | sinus_side)
        selected = connected_orbital_faces(
            candidates[safe], np.flatnonzero(footprint & restored), sinus_below[safe],
            centers, normals, bone.regular_faces, bone.n_points,
        )
        restored[selected] = True
        print(f"  眶底（X 侧 {side:+d}）双视点确认 {len(candidates):,} 面，保留上层 {len(selected):,} 面。", flush=True)

    additions = np.zeros_like(restored)
    for (cx, cz, side), seeds in zip(ORBIT_SIDES, views, strict=True):
        if len(seeds) < 2:
            continue
        center = cx - side * 13 * depth
        roof = (np.abs(x - center) <= 30 - 13 * depth) & (side * (x + 3) > 7)
        roof &= (y >= -266) & (y <= -191) & (z >= cz + 5) & (z <= cz + 42) & (normals[:, 2] < -.18)
        roof_faces = recover_orbital_wall(
            bone, locator, centers, normals, roof, restored, seeds, labels, inverse,
            class_ids, chamber, chamber_inverse, axis=2, direction_sign=-1,
        )
        additions[roof_faces] = True
        print(f"  眶顶（X 侧 {side:+d}）确认 {len(roof_faces):,} 个朝向眼眶的骨面。", flush=True)

        # Use the patient's validated orbital views to center the sidewall search.
        seed_x, seed_y, seed_z = np.median((seeds - offset) / scale, axis=0)
        seed_depth = np.clip((seed_y + 242) / 45, 0, 1)
        shift_x = np.clip(seed_x - (cx - side * 13 * seed_depth), -6, 6)
        center_z = np.clip(seed_z + 3, cz - 8, cz + 8)
        lateral = x - (center + shift_x)
        sidewalls = (np.abs(lateral) <= 36 - 13 * depth) & (side * (x + 3) > 4)
        sidewalls &= orbital_depth & (z >= center_z - 27) & (z <= center_z + 32) & (np.abs(normals[:, 2]) < .86)
        for name, wall_sign in (("内侧壁", -side), ("外侧壁", side)):
            sidewall = sidewalls & (wall_sign * lateral > 5)
            sidewall &= wall_sign * normals[:, 0] < -.22
            wall_faces = recover_orbital_wall(
                bone, locator, centers, normals, sidewall, restored | additions, seeds, labels, inverse,
                class_ids, chamber, chamber_inverse, axis=0, direction_sign=-wall_sign,
            )
            additions[wall_faces] = True
            print(f"  眼眶{name}（X 侧 {side:+d}）确认 {len(wall_faces):,} 个朝向眼眶的骨面。", flush=True)
    return restored, window, frontal_window, np.flatnonzero(additions)


# Build the aligned face and skull and export them together


def select_bone(bone, skin, labels, ids, affine, chamber, chamber_inverse, jaw, chin_z):
    locator = vtkStaticCellLocator()
    locator.SetDataSet(bone)
    locator.BuildLocator()
    centers = np.asarray(bone.points)[bone.regular_faces].mean(axis=1)
    normals = bone.cell_normals
    skin_visible = _skin_visible_faces(locator, centers, normals, skin)
    inverse = np.linalg.inv(affine)
    sinuses = _world_voxels(labels == ids["sinus_maxillary"], affine)
    offset, scale = _anatomy_alignment(bone, sinuses)
    local = (centers - offset) / scale
    nose = nasal_window(local)
    orbit, orbit_window, frontal_window, orbital_additions = orbit_visible(
        bone, locator, centers, normals, local, offset, scale, labels, inverse, chamber, chamber_inverse, ids,
    )
    frontal = front_visible(locator, centers, normals, frontal_window | nose)
    teeth = _tooth_faces(centers, _world_voxels(
        np.isin(labels, [ids["teeth_upper"], ids["teeth_lower"]]), affine,
    ))
    keep = skin_visible | orbit | frontal | teeth
    intracranial = np.zeros(len(centers), dtype=bool)
    sinus = intracranial.copy()
    inspected = keep & ~teeth
    intracranial[inspected], sinus[inspected] = chamber_facing(
        centers[inspected], normals[inspected], labels, ids, inverse, chamber, chamber_inverse,
    )
    # Directly observed orbit/nostril surfaces take precedence over voxel priors.
    internal = (intracranial | sinus) & ~(orbit | frontal)
    lingual = np.zeros(len(centers), dtype=bool)
    if jaw is not None:
        lingual = medial_jaw(locator, centers, normals, inspected, labels, inverse, ids["mandible"], jaw, chin_z)
    keep &= ~(internal | lingual)

    # Fill single missing triangles supported by two edge neighbors. An edge
    # alone is insufficient because both sides of thin bone can share a rim.
    edges = _edge_keys(bone.regular_faces, bone.n_points)
    candidates = np.flatnonzero(~keep & (orbit_window | nose))
    adjacent = np.isin(edges[candidates], np.unique(edges[keep])).sum(axis=1) >= 2
    stitch = candidates[adjacent]
    chamber_side, sinus_side = chamber_facing(
        centers[stitch], normals[stitch], labels, ids, inverse, chamber, chamber_inverse,
    )
    keep[stitch[~(chamber_side | sinus_side | lingual[stitch])]] = True
    restored = (orbit | frontal) & ~skin_visible
    print(f"  眶内/正斜前视角补回 {restored.sum():,} 面，额外筛除颅腔或鼻窦侧 {(internal & inspected).sum():,} 面、下颌内侧 {lingual.sum():,} 面。", flush=True)

    if not keep.any():
        raise ValueError("筛选后头骨表面为空。")
    result = _triangle_subset(bone, keep)
    protection = (teeth | orbit | frontal)[keep]
    result.cell_data[PROTECTED] = protection.astype(np.uint8)
    return result, orbital_additions


def append_orbital_faces(skull, raw_bone, face_ids, cut_y, cut_z):
    """Add verified faces without rerunning the original surface or fragment selection."""
    raw_faces = raw_bone.regular_faces[face_ids]
    vertices = raw_bone.points[raw_faces]
    inside_crop = ((vertices[:, :, 1] <= cut_y + 1e-4) & (vertices[:, :, 2] >= cut_z - 1e-4)).all(axis=1)
    raw_faces = raw_faces[inside_crop]
    if not len(raw_faces):
        return skull

    indices, faces = np.unique(raw_faces, return_inverse=True)
    points = raw_bone.points[indices]
    distances, remap = cKDTree(skull.points).query(points)
    fresh = distances > 1e-6
    remap[fresh] = skull.n_points + np.arange(fresh.sum())
    added = remap[faces.reshape(-1, 3)]
    existing = skull.regular_faces

    def triangle_keys(triangles):
        sorted_vertices = np.ascontiguousarray(np.sort(triangles, axis=1), dtype=np.int64)
        return sorted_vertices.view(np.dtype((np.void, 3 * sorted_vertices.itemsize))).ravel()

    keys = triangle_keys(added)
    _, first = np.unique(keys, return_index=True)
    new_faces = added[first[~np.isin(keys[first], triangle_keys(existing))]]
    if not len(new_faces):
        return skull

    point_count = skull.n_points + int(fresh.sum())
    original_edges = _edge_keys(existing, point_count)
    new_edges = _edge_keys(new_faces, point_count)
    edges, degrees = np.unique(np.concatenate((original_edges.ravel(), new_edges.ravel())), return_counts=True)
    conflicts = np.isin(new_edges, edges[degrees > 2]).any(axis=1)
    new_faces = new_faces[~conflicts]
    if not len(new_faces):
        return skull

    print(f"  额外补回眶顶与侧壁 {len(new_faces):,} 面。", flush=True)
    return pv.PolyData.from_regular_faces(
        np.concatenate((skull.points, points[fresh]), axis=0), np.vstack((existing, new_faces)),
    )


def build_meshes(labels, affine):
    ids = {name: index for index, name in get_task_classes(TASK).items()}
    if not np.any(labels == ids["skull"]) or not np.any(labels == ids["head"]):
        raise ValueError("分割未识别到颅骨或头部。")
    raw_bone = surface_from_mask(np.isin(labels, [ids[name] for name in BONE_CLASSES]), affine)
    raw_bone = raw_bone.smooth_taubin(**INITIAL_SMOOTHING).compute_normals()
    chamber, chamber_inverse = cranial_chamber(labels == ids["skull"], affine, raw_bone.bounds)
    head = surface_from_mask(labels > 0, affine, fill_cavities=True).extract_largest()
    head = head.smooth_taubin(**INITIAL_SMOOTHING)
    skin = smooth_face(head)
    jaw_mask = labels == ids["mandible"]
    jaw = None
    chin_z = head.bounds.z_min
    if jaw_mask.any():
        chin_z = float((np.argwhere(jaw_mask) @ affine[2, :3]).min() + affine[2, 3])
        jaw = surface_from_mask(jaw_mask, affine).smooth_taubin(**INITIAL_SMOOTHING)
    face = smooth_face(clip_anterior(head, *face_crop_planes(head, chin_z)))
    cut_y, cut_z = face.bounds.y_max, face.bounds.z_min
    if jaw is not None:
        original_count = face.n_cells
        face = trim_neck(face, jaw, chin_z)
        print(f"  面部去颈：{original_count:,} → {face.n_cells:,} 个三角面。", flush=True)
    else:
        print("  未识别下颌骨，沿用基础裁剪。", flush=True)
    skull, orbital_additions = select_bone(raw_bone, skin, labels, ids, affine, chamber, chamber_inverse, jaw, chin_z)
    skull = clip_anterior(skull, cut_y, cut_z)
    if not skull.n_cells:
        raise ValueError("裁剪后头骨表面为空。")
    skull = remove_skull_fragments(skull)
    if len(orbital_additions):
        skull = append_orbital_faces(skull, raw_bone, orbital_additions, cut_y, cut_z)
    return face, skull


def save_meshes(meshes, output_dir):
    paths = [output_dir / name for name in OUTPUT_NAMES]
    if any(path.exists() for path in paths):
        raise FileExistsError("目标 STL 已存在，请指定新的 --output-dir。")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ct-switch-", dir=output_dir) as temporary:
        for mesh, path in zip(meshes, paths, strict=True):
            if not mesh.n_cells or not mesh.is_all_triangles or not np.isfinite(mesh.points).all():
                raise ValueError(f"无效的三角网格：{path.name}")
            mesh.save(Path(temporary) / path.name)
        published = []
        try:
            for path in paths:
                if path.exists():
                    raise FileExistsError(f"目标 STL 已存在：{path}")
                (Path(temporary) / path.name).rename(path)
                published.append(path)
        except OSError:
            for path in published:
                path.unlink()
            raise
    for mesh, path in zip(meshes, paths, strict=True):
        print(f"已保存 {path}（{mesh.n_cells:,} 个三角面）", flush=True)


def main():
    parser = argparse.ArgumentParser(description="从头面部 CT 提取去颈人脸和保留眼眶细节的头骨外表面。")
    parser.add_argument("ct", type=Path, help="单一 DICOM CT 序列文件夹，或 NIfTI CT 文件")
    parser.add_argument("--output-dir", type=Path, help="STL 输出目录，默认 mesh_try 下的同名病例目录")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="推理设备，默认 gpu")
    args = parser.parse_args()

    ct = args.ct.resolve()
    try:
        validate_input(ct)
        if ct.is_dir():
            case_name = ct.name
        else:
            case_name = ct.name[:-7] if ct.name.lower().endswith(".nii.gz") else ct.stem
        output_dir = (args.output_dir or DEFAULT_OUTPUT / case_name).resolve()
        if any((output_dir / name).exists() for name in OUTPUT_NAMES):
            raise FileExistsError(f"目标 STL 已存在，请指定新的 --output-dir：{output_dir}")
        print(f"正在分割 CT：{ct}", flush=True)
        result = segment_ct(ct, args.device)
        # NIfTI uses RAS. Export STL in LPS millimeters for Slicer.
        affine = np.diag([-1, -1, 1, 1]) @ result.affine
        meshes = build_meshes(np.asarray(result.dataobj), affine)
        save_meshes(meshes, output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"处理失败：{error}\n")


if __name__ == "__main__":
    main()
