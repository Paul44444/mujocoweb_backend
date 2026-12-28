"""Load-time accelerations for the warm Isaac web worker.

Both helpers keep results identical to the original code paths:

* ``install_usd_path_cache`` answers Isaac Lab's USD availability probe for
  files that exist on local disk without its 0.1 s asyncio polling, and
  remembers positive answers for remote (Nucleus/S3) paths.
* ``split_material_meshes_fast`` is the numpy version of
  ``isaac_cell_lab_render.split_material_meshes`` (same prims, same values).
"""
from __future__ import annotations

import os

import numpy as np

_available: set[str] = set()


def install_usd_path_cache() -> None:
    import isaaclab.utils.assets as assets
    from isaaclab.sim.spawners.from_files import from_files

    original = getattr(assets.check_usd_path_with_timeout, "__wrapped__", assets.check_usd_path_with_timeout)

    def cached_check(usd_path: str, *args, **kwargs) -> bool:
        path = str(usd_path)
        if path in _available or ("://" not in path and os.path.isfile(path)):
            return True
        result = original(usd_path, *args, **kwargs)
        if result:
            _available.add(path)
        return result

    cached_check.__wrapped__ = original
    assets.check_usd_path_with_timeout = cached_check
    from_files.check_usd_path_with_timeout = cached_check


def _take(values, index: np.ndarray):
    """values[index] for a Vt array, returned as the same Vt type."""
    try:
        return type(values).FromNumpy(np.asarray(values)[index])
    except Exception:  # Vt types without numpy support: original slow path
        return [values[i] for i in index.tolist()]


def split_material_meshes_fast(root) -> None:
    from pxr import Usd, UsdGeom, UsdShade, Vt

    stage = root.GetStage()
    for prim in list(Usd.PrimRange(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        subsets = [UsdGeom.Subset(p) for p in prim.GetChildren() if p.IsA(UsdGeom.Subset)]
        subsets = [s for s in subsets if s.GetFamilyNameAttr().Get() == "materialBind"]
        if len(subsets) < 2:
            continue
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        points = mesh.GetPointsAttr().Get()
        normals = mesh.GetNormalsAttr().Get()
        normal_interpolation = mesh.GetNormalsInterpolation()
        primvars = [
            (variable, variable.GetAttr().Get())
            for variable in UsdGeom.PrimvarsAPI(mesh).GetPrimvars()
        ]
        group = UsdGeom.Xform.Define(stage, prim.GetPath().GetParentPath().AppendChild(prim.GetName() + "_RenderParts"))
        group.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
        for serial, subset in enumerate(subsets):
            faces = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int64)
            face_counts = counts[faces]
            starts = offsets[faces]
            if len(faces):
                corner_base = np.repeat(starts - np.concatenate(([0], np.cumsum(face_counts)[:-1])), face_counts)
                corners = corner_base + np.arange(int(face_counts.sum()), dtype=np.int64)
            else:
                corners = np.zeros(0, dtype=np.int64)
            part = UsdGeom.Mesh.Define(stage, group.GetPath().AppendChild(f"Material_{serial}"))
            part.CreatePointsAttr(points)
            part.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(face_counts.astype(np.int32)))
            part.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices[corners].astype(np.int32)))
            part.CreateSubdivisionSchemeAttr(mesh.GetSubdivisionSchemeAttr().Get())
            part.CreateOrientationAttr(mesh.GetOrientationAttr().Get())
            part.CreateDoubleSidedAttr(True)

            def select(values, interpolation):
                if interpolation == "faceVarying":
                    return _take(values, corners)
                if interpolation == "uniform":
                    return _take(values, faces)
                return values

            if normals is not None and len(normals):
                part.CreateNormalsAttr(select(normals, normal_interpolation))
                part.SetNormalsInterpolation(normal_interpolation)
            for variable, values in primvars:
                if values is None:
                    continue
                interpolation = variable.GetInterpolation()
                target = UsdGeom.PrimvarsAPI(part).CreatePrimvar(variable.GetPrimvarName(),
                    variable.GetTypeName(), interpolation, variable.GetElementSize())
                if variable.IsIndexed():
                    target.Set(values)
                    target.SetIndices(select(variable.GetIndices(), interpolation))
                else:
                    target.Set(select(values, interpolation))
            material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            if material:
                UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(material)
        mesh.CreateVisibilityAttr("invisible")
