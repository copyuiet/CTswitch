"""Select the external bone triangles and retain the detailed facial regions."""

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator


# LPS bounding box of the test skull used to define the orbital and nasal
# windows. Landmark alignment transfers those windows to the input scan.
REFERENCE_SKULL_BOUNDS = np.array([
    [-80.0983, -267.7116, -18.0657],
    [71.3516, -80.5212, 225.2648],
])
REFERENCE_SINUS_MIDPOINT = np.array([-5.03125, -224.28125, 82.0])
REFERENCE_SINUS_SEPARATION = 51.625
PROTECTED = 'facial_anatomy'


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


def _facial_windows(coordinates):
    x, y, z = coordinates.T
    depth = np.clip((y + 242.0) / 43.0, 0, 1)
    orbital = np.zeros(len(x), dtype=bool)
    for center_x, center_z in ((-37 + 15 * depth, 117 - 2 * depth), (31 - 14 * depth, 113 - 2 * depth)):
        orbital |= ((x - center_x) / (24 - 12 * depth)) ** 2 + ((z - center_z) / (21 - 10 * depth)) ** 2 <= 1
    orbital &= (y >= -266) & (y <= -199)

    nasal_width = np.interp(z, [64, 75, 91, 112, 118], [10, 17, 15, 10, 7])
    nasal_depth = np.interp(z, [64, 80, 94, 108, 118], [-214, -207, -208, -222, -235])
    nasal = (np.abs(x + 4) <= nasal_width) & (z >= 64) & (z <= 118) & (y <= nasal_depth)
    return orbital, nasal


def _edge_keys(faces, vertex_count):
    vertices = faces.astype(np.uint64)
    next_vertices = np.roll(vertices, -1, axis=1)
    bits = (vertex_count - 1).bit_length()
    return (np.minimum(vertices, next_vertices) << bits) | np.maximum(vertices, next_vertices)


def _orbit_ray_faces(locator, coordinates, normals, offset, scale):
    """Recover occluded orbital walls from the front and roof from below."""
    x, y, z = coordinates.T
    right_side = (x > -63) & (x < -9) & (z > 95) & (z < 146)
    left_side = (x > 8) & (x < 59) & (z > 91) & (z < 142)
    eligible = (right_side | left_side) & (y >= -255) & (y <= -193)
    restored = np.zeros(len(x), dtype=bool)
    frontal_aims = ((0, 1, 0), (.15, 1, 0), (-.15, 1, 0), (0, 1, .15), (0, 1, -.15),
                    (.10, 1, -.12), (-.10, 1, -.12))
    upward_aims = ((0, 0, 1), (.25, 0, 1), (-.25, 0, 1), (0, .25, 1), (0, -.25, 1),
                    (.21, .15, 1), (-.21, -.15, 1), (0, -.33, 1), (.33, 0, 1), (-.33, 0, 1))
    for center_x, center_z, interior_z, side in ((-35, 117, 113, -1), (30, 113, 109, 1)):
        grid_x, grid_z = np.meshgrid(np.arange(center_x - 25, center_x + 25, .16),
                                     np.arange(center_z - 20, center_z + 20, .16))
        entrance = ((grid_x - center_x) / 24.1) ** 2 + ((grid_z - center_z) / 19.1) ** 2 <= 1
        front = np.column_stack((grid_x[entrance], np.full(entrance.sum(), -245.0), grid_z[entrance]))
        for aim in frontal_aims:
            direction = np.asarray(aim)
            hits = _first_hits(locator, (front - 145 * direction) * scale + offset,
                               (front + 138 * direction) * scale + offset)
            hits = hits[hits >= 0]
            restored[hits[eligible[hits]]] = True

        grid_x, grid_y = np.meshgrid(np.arange(center_x - 25, center_x + 26, .16), np.arange(-250, -199, .16))
        depth = np.clip((grid_y + 242) / 42, 0, 1)
        middle = center_x - side * 13 * depth
        interior = ((grid_x - middle) / (21.5 - 9 * depth)) ** 2 + ((grid_y + 229) / 25.5) ** 2 <= 1
        start = np.column_stack((grid_x[interior], grid_y[interior], interior_z + 1.5 * depth[interior]))
        for aim in upward_aims:
            direction = np.asarray(aim) * scale
            world_start = start * scale + offset
            hits = _first_hits(locator, world_start, world_start + 35 * direction)
            hits = hits[hits >= 0]
            # Upward rays starting in bone first hit an outward-facing exit.
            facing = normals[hits] @ (direction / np.linalg.norm(direction)) < -0.035
            restored[hits[eligible[hits] & facing & (z[hits] > interior_z)]] = True
    return restored, eligible


def _triangle_subset(mesh, keep):
    faces = mesh.regular_faces[keep]
    points, remapped = np.unique(faces, return_inverse=True)
    return pv.PolyData.from_regular_faces(mesh.points[points], remapped.reshape(-1, 3))


def select_skull_surface(bone, skin, labels, class_ids, affine):
    """Extract first-hit faces and restore protected anatomy from the raw skull."""
    locator = vtkStaticCellLocator()
    locator.SetDataSet(bone)
    locator.BuildLocator()
    centers = np.asarray(bone.points)[bone.regular_faces].mean(axis=1)
    normals = bone.cell_normals
    visible = _skin_visible_faces(locator, centers, normals, skin)
    print(f'  首交点保留 {visible.sum():,} 个原始三角面。', flush=True)

    sinuses = _world_voxels(labels == class_ids['sinus_maxillary'], affine)
    offset, scale = _anatomy_alignment(bone, sinuses)
    local = (centers - offset) / scale
    orbit, nose = _facial_windows(local)
    tooth_labels = [class_ids[name] for name in ('teeth_upper', 'teeth_lower')]
    teeth = _tooth_faces(centers, _world_voxels(np.isin(labels, tooth_labels), affine))
    orbital_rays, orbital_window = _orbit_ray_faces(locator, local, normals, offset, scale)
    edges = _edge_keys(bone.regular_faces, bone.n_points)
    neighbors = np.isin(edges, np.unique(edges[orbital_rays & ~(visible | orbit)])).any(axis=1)
    orbit |= orbital_rays | (neighbors & orbital_window)
    protected = orbit | nose | teeth
    keep = visible | protected
    print(f'  眼眶、鼻部和牙列补回 {(protected & ~visible).sum():,} 个原始三角面。', flush=True)
    if not keep.any():
        raise ValueError('没有筛选出可用的头骨外表面，请检查分割和扫描范围。')

    # Leave existing details adjacent to the three regions in place during
    # fragment removal, including immediately adjacent thin bone surfaces.
    x, y, z = local.T
    nasal_margin = (x >= -22) & (x <= 15) & (y <= -203) & (z >= 63) & (z <= 118)
    dental_margin = (x >= -46.6) & (x <= 30.4) & (y <= -202.9) & (z >= 5.9) & (z <= 58.9)
    result = _triangle_subset(bone, keep)
    result.cell_data[PROTECTED] = (protected | orbital_window | nasal_margin | dental_margin)[keep].astype(np.uint8)
    return result


def remove_skull_fragments(mesh):
    """Remove detached patches outside the protected facial anatomy."""
    edges = _edge_keys(mesh.regular_faces, mesh.n_points).ravel()
    order = np.argsort(edges, kind='stable')
    shared = np.diff(edges[order]) == 0
    row, col = order[:-1][shared] // 3, order[1:][shared] // 3
    graph = coo_matrix((np.ones(len(row), dtype=bool), (row, col)), shape=(mesh.n_cells, mesh.n_cells)).tocsr()
    count, groups = connected_components(graph, directed=False)
    sizes = np.bincount(groups, minlength=count)
    retained = np.bincount(groups, weights=mesh.cell_data[PROTECTED], minlength=count) > 0
    retained[sizes.argmax()] = True
    keep = retained[groups]
    print(f'  清理 {(~retained).sum():,} 块孤立碎片，共 {(~keep).sum():,} 个三角面。', flush=True)
    return _triangle_subset(mesh, keep).compute_normals(split_vertices=False)
