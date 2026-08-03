"""Minimal pyvista compatibility layer.

The test suite uses a compact JSON representation for PolyData fixtures, while
cluster post-processing reads real VTK XML files. This module supports both so
the local shim does not shadow VTK-capable readers in production workflows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
except Exception:  # pragma: no cover - exercised only without optional VTK
    vtk = None
    numpy_to_vtk = None
    vtk_to_numpy = None


def _require_vtk():
    if vtk is None or vtk_to_numpy is None or numpy_to_vtk is None:
        raise ImportError("VTK is required to read real .vtp/.vtu files")


class PolyData:
    def __init__(self, points=None, *, _vtk_data=None):
        self._vtk_data = _vtk_data
        self._point_data_overrides: dict[str, np.ndarray] = {}
        if points is None:
            points = np.zeros((0, 3), dtype=float)
        self.points = np.asarray(points, dtype=float)
        self.lines = np.asarray([], dtype=np.int64)
        self.point_data = _PointData(self)

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        if self.points.size == 0:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        return (
            float(mins[0]),
            float(maxs[0]),
            float(mins[1]),
            float(maxs[1]),
            float(mins[2]),
            float(maxs[2]),
        )

    @property
    def n_points(self) -> int:
        return int(len(self.points))

    def sample(self, mesh):
        if self._vtk_data is not None and getattr(mesh, "_vtk_data", None) is not None:
            _require_vtk()
            probe = vtk.vtkProbeFilter()
            probe.SetInputData(self._vtk_data)
            probe.SetSourceData(mesh._vtk_data)
            probe.Update()
            return _wrap_vtk_dataset(probe.GetOutput())
        return self

    def tube(self, radius=None):
        if self._vtk_data is not None:
            _require_vtk()
            tube = vtk.vtkTubeFilter()
            tube.SetInputData(self._vtk_data)
            if radius is not None:
                tube.SetRadius(float(radius))
            tube.Update()
            return _wrap_vtk_dataset(tube.GetOutput())
        return self

    def extract_surface(self):
        return self

    def save(self, path: str | Path) -> None:
        payload = {
            "points": self.points.tolist(),
            "lines": self.lines.tolist(),
            "point_data": {
                name: np.asarray(self.point_data[name]).tolist()
                for name in self.point_data.keys()
            },
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")


DataSet = PolyData


class _PointData:
    def __init__(self, owner: PolyData):
        self._owner = owner

    def __contains__(self, name: str) -> bool:
        return name in self.keys()

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._owner._point_data_overrides:
            return self._owner._point_data_overrides[name]
        if self._owner._vtk_data is None:
            raise KeyError(name)
        array = self._owner._vtk_data.GetPointData().GetArray(name)
        if array is None:
            raise KeyError(name)
        return vtk_to_numpy(array)

    def __setitem__(self, name: str, values) -> None:
        array_values = np.asarray(values)
        self._owner._point_data_overrides[name] = array_values
        if self._owner._vtk_data is not None:
            _require_vtk()
            vtk_array = numpy_to_vtk(array_values, deep=True)
            vtk_array.SetName(name)
            self._owner._vtk_data.GetPointData().AddArray(vtk_array)

    def keys(self):
        names = set(self._owner._point_data_overrides)
        if self._owner._vtk_data is not None:
            point_data = self._owner._vtk_data.GetPointData()
            for idx in range(point_data.GetNumberOfArrays()):
                names.add(point_data.GetArrayName(idx))
        return list(names)

    def items(self):
        for name in self.keys():
            yield name, self[name]


def _read_json_polydata(path: Path) -> PolyData:
    payload = json.loads(path.read_text(encoding="utf-8"))
    poly = PolyData(payload.get("points", []))
    poly.lines = np.asarray(payload.get("lines", []), dtype=np.int64)
    for name, values in payload.get("point_data", {}).items():
        poly.point_data[name] = np.asarray(values)
    return poly


def _vtk_points_to_numpy(dataset) -> np.ndarray:
    points = dataset.GetPoints()
    if points is None:
        return np.zeros((0, 3), dtype=float)
    return vtk_to_numpy(points.GetData()).astype(float, copy=False)


def _vtk_lines_to_numpy(polydata) -> np.ndarray:
    lines = polydata.GetLines()
    if lines is None or lines.GetNumberOfCells() == 0:
        return np.asarray([], dtype=np.int64)
    return vtk_to_numpy(lines.GetData()).astype(np.int64, copy=False)


def _wrap_vtk_dataset(dataset) -> PolyData:
    if dataset.IsA("vtkPolyData"):
        poly = PolyData(_vtk_points_to_numpy(dataset), _vtk_data=dataset)
        poly.lines = _vtk_lines_to_numpy(dataset)
        return poly
    return DataSet(_vtk_points_to_numpy(dataset), _vtk_data=dataset)


def _read_vtk_xml(path: Path) -> PolyData:
    _require_vtk()
    suffix = path.suffix.lower()
    if suffix == ".vtp":
        reader = vtk.vtkXMLPolyDataReader()
    elif suffix == ".vtu":
        reader = vtk.vtkXMLUnstructuredGridReader()
    else:
        raise ValueError(f"unsupported VTK file type: {path}")
    reader.SetFileName(str(path))
    reader.Update()
    return _wrap_vtk_dataset(reader.GetOutput())


def read(path: str | Path) -> PolyData:
    path_obj = Path(path)
    with path_obj.open("rb") as stream:
        first = stream.read(1)
    if first == b"{":
        return _read_json_polydata(path_obj)
    return _read_vtk_xml(path_obj)


def Line(start, end) -> PolyData:
    poly = PolyData(np.asarray([start, end], dtype=float))
    poly.lines = np.asarray([2, 0, 1], dtype=np.int64)
    return poly


class Plotter:
    def __init__(self, off_screen=True, window_size=None):
        self.off_screen = off_screen
        self.window_size = window_size
        self.camera_position = (
            (1.0, 1.0, 1.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )

    def add_mesh(self, mesh, scalars=None, cmap=None, show_scalar_bar=True, **kwargs):
        return None

    def view_isometric(self):
        self.camera_position = (
            (1.0, 1.0, 1.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )
        return None

    def reset_camera_clipping_range(self):
        return None

    def set_background(self, color):
        return None

    def screenshot(self, path: str | Path):
        Path(path).write_bytes(b"")

    def close(self):
        return None
