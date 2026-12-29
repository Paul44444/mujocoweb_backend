"""Builds assets/gear_rod_stand.usda: a plate with one upright rod for the task ``gear_rod``.

The rod sits where NVIDIA's Factory gear base has its middle peg (x = 20.25 mm)
and has the same 9.5 mm diameter, so Factory's medium gear (10 mm bore) fits
with 0.25 mm of play all round. Rod and plate are separate SDF colliders; the
body is a fixed-base articulation, as Factory expects of its fixed asset.

Run with Isaac Lab's Python: build_gear_rod_asset.py
"""
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent / "assets" / "gear_rod_stand.usda"
ROD_X = 0.02025
ROD_RADIUS = 0.00475
CHAMFER = 0.001
PLATE = (0.08, 0.07, 0.005)
ROD_HEIGHT = 0.03
SEGMENTS = 128


def lathe(profile):
    """Watertight mesh from (radius, z) rings, closed by a centre vertex at both ends."""
    angles = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    points = [(ROD_X + r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in angles]
    bottom, top = len(points), len(points) + 1
    points += [(ROD_X, 0.0, profile[0][1]), (ROD_X, 0.0, profile[-1][1])]
    faces = []
    for i in range(SEGMENTS):
        j = (i + 1) % SEGMENTS
        faces.append((bottom, j, i))
        for ring in range(len(profile) - 1):
            a, b = ring * SEGMENTS, (ring + 1) * SEGMENTS
            faces += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
        last = (len(profile) - 1) * SEGMENTS
        faces.append((top, last + i, last + j))
    return points, faces


def box(size):
    x, y, z = size
    points = [(sx * x / 2 + ROD_X, sy * y / 2, sz * z) for sz in (0, 1) for sy in (-1, 1) for sx in (-1, 1)]
    faces = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
             (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    return points, faces


def volume(points, faces):
    p = np.array(points)[np.array(faces)]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def main():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    OUTPUT.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(OUTPUT))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/gear_rod_stand")
    stage.SetDefaultPrim(root.GetPrim())
    body = UsdGeom.Xform.Define(stage, "/gear_rod_stand/stand")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.05)

    top = PLATE[2] + ROD_HEIGHT
    rings = [(ROD_RADIUS, z) for z in np.linspace(0.001, top - CHAMFER, 8)]
    parts = {
        "plate": (box(PLATE), (0.25, 0.27, 0.30), 0.3),
        "rod": (lathe(rings + [(ROD_RADIUS - CHAMFER, top)]), (0.95, 0.45, 0.08), 0.6),
    }
    for name, ((points, faces), color, metallic) in parts.items():
        assert volume(points, faces) > 0, f"{name}: faces point inwards"
        mesh = UsdGeom.Mesh.Define(stage, f"/gear_rod_stand/stand/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateExtentAttr([Gf.Vec3f(*map(float, np.min(points, 0))), Gf.Vec3f(*map(float, np.max(points, 0)))])
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
        prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
        prim.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int).Set(256)
        material = UsdShade.Material.Define(stage, f"/gear_rod_stand/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/gear_rod_stand/Looks/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    joint = UsdPhysics.FixedJoint.Define(stage, "/gear_rod_stand/root_joint")
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    joint.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    stage.GetRootLayer().Save()
    print("BUILD PASS", OUTPUT, OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    main()
    app.close()
