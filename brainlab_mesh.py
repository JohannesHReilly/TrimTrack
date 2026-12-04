"""
brainlab_mesh.py

Parser for Brainlab Fibertracking DICOM exports.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pydicom
from pydicom.tag import Tag

# --- Segment Description tag 
SEGMENT_DESCRIPTION_TAG = Tag(0x0062, 0x0006)

# --- Surface Mesh module tags 
SURFACE_SEQUENCE = Tag(0x0066, 0x0002)
SURFACE_NUMBER = Tag(0x0066, 0x0003)
RECOMMENDED_PRESENTATION_TYPE = Tag(0x0066, 0x000D)
SURFACE_POINTS_SEQUENCE = Tag(0x0066, 0x0011)
NUMBER_OF_SURFACE_POINTS = Tag(0x0066, 0x0015)
POINT_COORDINATES_DATA = Tag(0x0066, 0x0016)
SURFACE_MESH_PRIMITIVES_SEQUENCE = Tag(0x0066, 0x0013)
TRIANGLE_POINT_INDEX_LIST = Tag(0x0066, 0x0023)       
LONG_TRIANGLE_POINT_INDEX_LIST = Tag(0x0066, 0x0043)  
LINE_SEQUENCE = Tag(0x0066, 0x0028)
PRIMITIVE_POINT_INDEX_LIST = Tag(0x0066, 0x0029)       
LONG_PRIMITIVE_POINT_INDEX_LIST = Tag(0x0066, 0x0040)  


@dataclass
class Surface:
    """One parsed (0066,0002) Surface Sequence item."""
    number: int
    presentation_type: str | None
    points: np.ndarray                      
    streamlines: list[np.ndarray] = field(default_factory=list)   
    triangles: np.ndarray | None = None      

    @property
    def kind(self) -> str:
        if self.streamlines:
            return "streamlines"
        if self.triangles is not None and len(self.triangles):
            return "mesh"
        return "empty"

    def all_points(self) -> np.ndarray:
        """Every point belonging to this surface, pooled (for mesh: the
        vertex array; for streamlines: all streamline points concatenated)."""
        if self.streamlines:
            return np.vstack(self.streamlines) if self.streamlines else self.points
        return self.points


def find_all_dicom_files(folder: str) -> list[str]:
    """Every readable DICOM file sitting directly inside `folder`."""
    found = []
    for root, _, files in os.walk(folder):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                pydicom.dcmread(file_path, stop_before_pixels=True)
                found.append(file_path)
            except Exception:
                continue
        break
    return found


def find_first_dicom_file_recursive(folder: str) -> str | None:
    """searches the whole subtree under `folder`."""
    for root, _, files in os.walk(folder):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                pydicom.dcmread(file_path, stop_before_pixels=True)
                return file_path
            except Exception:
                continue
    return None


def is_surface_mesh_dicom(ds: pydicom.Dataset) -> bool:
    return SURFACE_SEQUENCE in ds


def extract_segment_description(ds: pydicom.Dataset) -> list[str]:
    """search the dataset for the Segment Description text (0062,0006)."""
    found = []

    def recursive_extract(dataset):
        for elem in dataset:
            if elem.tag == SEGMENT_DESCRIPTION_TAG:
                found.append(str(elem.value))
            if elem.VR == "SQ":
                for item in elem.value:
                    recursive_extract(item)

    recursive_extract(ds)
    return found


def parse_tract_params(description_text: str) -> dict | None:
    """Pull method (dti/csd), FA-or-amplitude threshold, and refinement %
    from a tract's Segment Description text."""
    method_match = re.search(r"Method:\s*(DTI|CSD)", description_text, re.IGNORECASE)
    ref_match = re.search(r"Refinement:\s*([\d.]+)\s*%", description_text, re.IGNORECASE)

    if not method_match or not ref_match:
        return None

    method = method_match.group(1).lower()
    refinement_pct = float(ref_match.group(1))

    if method == "dti":
        val_match = re.search(r"Minimum FA:\s*([\d.]+)", description_text, re.IGNORECASE)
        if not val_match:
            return None
        return {
            "method": "dti",
            "param_prefix": "fa",
            "param_value": float(val_match.group(1)),
            "refinement_pct": refinement_pct,
        }
    else:  # csd
        val_match = re.search(r"Minimum amplitude:\s*([\d.]+)", description_text, re.IGNORECASE)
        if not val_match:
            return None
        return {
            "method": "csd",
            "param_prefix": "amp",
            "param_value": float(val_match.group(1)),
            "refinement_pct": refinement_pct,
        }


def _points_from_coord_elem(elem) -> np.ndarray:
    """(0066,0016) Point Coordinates Data -> (N, 3) float64 array."""
    raw = elem.value
    if isinstance(raw, (bytes, bytearray)):
        dtype = np.float64 if elem.VR == "OD" else np.float32
        flat = np.frombuffer(raw, dtype=dtype)
    else:
        flat = np.asarray(raw, dtype=np.float64)
    if flat.size % 3 != 0:
        raise ValueError(f"Point Coordinates Data has {flat.size} values, not divisible by 3")
    return flat.reshape(-1, 3).astype(np.float64)


def _indices_from_elem(elem) -> np.ndarray:
    """A Point Index List element (OW -> uint16, OL -> uint32) -> 0-based
    int array."""
    raw = elem.value
    if isinstance(raw, (bytes, bytearray)):
        dtype = np.uint32 if elem.VR == "OL" else np.uint16
        flat = np.frombuffer(raw, dtype=dtype)
    else:
        flat = np.asarray(raw, dtype=np.int64)
    return flat.astype(np.int64) - 1


def _check_indices(idx: np.ndarray, n_points: int, what: str) -> None:
    if idx.size and (idx.min() < 0 or idx.max() >= n_points):
        raise ValueError(
            f"{what}: point indices out of range (raw DICOM indices {idx.min() + 1}..{idx.max() + 1}, "
            f"valid 1..{n_points}). The export may use 0-based indices or be corrupt.")


def lps_to_ras(points: np.ndarray) -> np.ndarray:
    out = points.copy()
    out[:, 0] *= -1  # L -> R
    out[:, 1] *= -1  # P -> A
    return out


def extract_surfaces(ds: pydicom.Dataset) -> list[Surface]:
    if not is_surface_mesh_dicom(ds):
        raise ValueError("Not a Surface Mesh DICOM object (no (0066,0002) Surface Sequence)")

    surfaces = []
    for i, surf_item in enumerate(ds[SURFACE_SEQUENCE].value, start=1):
        number_elem = surf_item.get(SURFACE_NUMBER, None)
        number = int(number_elem.value) if number_elem is not None else i

        pres_elem = surf_item.get(RECOMMENDED_PRESENTATION_TYPE, None)
        presentation_type = str(pres_elem.value) if pres_elem is not None else None

        sp_seq = surf_item.get(SURFACE_POINTS_SEQUENCE, None)
        if sp_seq is None or len(sp_seq.value) == 0:
            points = np.zeros((0, 3))
        else:
            sp_item = sp_seq.value[0]
            coord_elem = sp_item.get(POINT_COORDINATES_DATA, None)
            points = _points_from_coord_elem(coord_elem) if coord_elem is not None else np.zeros((0, 3))

        streamlines: list[np.ndarray] = []
        triangles = None

        prim_seq = surf_item.get(SURFACE_MESH_PRIMITIVES_SEQUENCE, None)
        if prim_seq is not None and len(prim_seq.value):
            prim_item = prim_seq.value[0]

            tri_elem = prim_item.get(TRIANGLE_POINT_INDEX_LIST, None)
            if tri_elem is None or tri_elem.value in (None, b""):
                tri_elem = prim_item.get(LONG_TRIANGLE_POINT_INDEX_LIST, None)
            if tri_elem is not None and tri_elem.value not in (None, b""):
                tri_idx = _indices_from_elem(tri_elem)
                _check_indices(tri_idx, len(points), f"surface {number}, triangles")
                if tri_idx.size % 3 == 0 and tri_idx.size:
                    triangles = tri_idx.reshape(-1, 3)

            line_seq = prim_item.get(LINE_SEQUENCE, None)
            if line_seq is not None:
                for line_item in line_seq.value:
                    idx_elem = line_item.get(PRIMITIVE_POINT_INDEX_LIST, None)
                    if idx_elem is None or idx_elem.value in (None, b""):
                        idx_elem = line_item.get(LONG_PRIMITIVE_POINT_INDEX_LIST, None)
                    if idx_elem is None or idx_elem.value in (None, b""):
                        continue
                    idx = _indices_from_elem(idx_elem)
                    _check_indices(idx, len(points), f"surface {number}, line {len(streamlines) + 1}")
                    streamlines.append(points[idx])

        surfaces.append(Surface(
            number=number,
            presentation_type=presentation_type,
            points=points,
            streamlines=streamlines,
            triangles=triangles,
        ))

    return surfaces


def load_tract_file(dicom_path: str, to_ras: bool = False) -> list[Surface]:
    ds = pydicom.dcmread(dicom_path)
    surfaces = extract_surfaces(ds)
    if to_ras:
        for s in surfaces:
            s.points = lps_to_ras(s.points)
            s.streamlines = [lps_to_ras(sl) for sl in s.streamlines]
    return surfaces
