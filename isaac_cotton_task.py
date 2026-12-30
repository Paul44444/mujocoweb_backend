"""Lift a cotton cloth: NVIDIA's cloth task with a fine mesh and the properties of a real fabric.

Differences from Isaac-Lift-Cloth-Franka: about twelve times as many points in an even triangle mesh
(equally stiff in every direction), typical cotton properties, a solver that converges on a fine mesh
(isaac_cloth_solver.py), and a cloth that cannot pass through itself.
"""
import gymnasium as gym
import numpy as np
import trimesh
from isaaclab.sim.spawners.meshes import meshes
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab_newton.physics import VBDSolverCfg
from isaaclab_newton.physics.vbd_solver import VBDSolver
from isaaclab_newton.sim.spawners.materials import NewtonSurfaceDeformableBodyMaterialCfg
from isaaclab_tasks.core.lift.config.franka_soft.agents.rsl_rl_ppo_cfg import FrankaClothPPORunnerCfg
from isaaclab_tasks.core.lift.config.franka_soft.franka_cloth_env_cfg import FrankaClothEnvCfg
from isaaclab_tasks.utils import resolve_presets

from isaac_cloth_solver import ClothVBD

WIDTH, HEIGHT = 0.2, 0.18  # of the cloth [m]; the blocks that hold it are 0.15 high, so 3 cm stick out.
# Upright cotton buckles under its own weight from twice its bending length on (4 cm).
EDGE = 0.00715  # side of a triangle [m]
WEIGHT = 0.2  # [kg/m^2], a medium cotton
BENDING_LENGTH = 0.02  # [m], how far cotton carries itself; stiffness = weight * g * length^3 (Peirce)
STRETCH = 150.0  # Lame parameters [N/m]; together a tensile stiffness of 400 N/m
COARSE = 10  # triangles across the cloth in training
TRAIN = (25, 10)  # solver settings of the training, as GLOBAL and SWEEPS
FRICTION = 0.6  # cotton on cotton
GAP = (0.006, 0.01)  # between the blocks [m]
CONTACT = 1.0e7  # stiffness of the contact per area [N/m per m^2], as in NVIDIA's cloth. Shared by the points: a finer mesh must
# not press harder on the light fingers, or the grasp blows up.
DAMPING = 0.001  # damping of the contact as a share of its stiffness [s]
WAVES = 0.0003  # the cloth is not perfectly flat [m]; otherwise it could stand upright like a sheet of glass
SELF = True
BUFFER = 64
REACH, CHECK = 0.007, 5  # a point moves at most 0.4 * REACH between two self-contact checks; one check every CHECK sweeps
GLOBAL, SWEEPS = 60, 10  # solver: conjugate-gradient iterations over the whole cloth, then sweeps for the contacts


def cloth_mesh(width: float, height: float, edge: float):
    """Even-sided triangles; a grid of halved squares would be three times stiffer along one diagonal."""
    columns = max(1, round(width / edge))
    side = width / columns
    rows = 2 * max(1, round(height / (side * 3**0.5)))
    points, lines, faces = [], [], []
    for j in range(rows + 1):
        inner = np.arange(columns + 1) * side if j % 2 == 0 else np.concatenate([[0], (np.arange(columns) + 0.5) * side, [width]])
        lines.append(np.arange(len(inner)) + len(points))
        points += [(x - width / 2, j * height / rows - height / 2, 0.0) for x in inner]
    points = np.array(points)
    for low, high in zip(lines[:-1], lines[1:]):
        i = k = 0
        while i < len(low) - 1 or k < len(high) - 1:
            if k == len(high) - 1 or (i < len(low) - 1 and points[low[i + 1], 0] <= points[high[k + 1], 0]):
                faces.append((low[i], low[i + 1], high[k]))
                i += 1
            else:
                faces.append((low[i], high[k + 1], high[k]))
                k += 1
    return points, np.array(faces)


@clone
def spawn_cloth(prim_path, cfg, translation=None, orientation=None, **kwargs):
    points, faces = cloth_mesh(*cfg.size, cfg.size[0] / cfg.edge_refinement)
    points[:, 2] = WAVES * np.sin(points[:, 0] * 47 + 1) * np.cos(points[:, 1] * 38 + 0.5)
    cfg = cfg.replace(edge_refinement=max(1.0, 0.7 * cfg.edge_refinement))  # the mesh is fine enough; rounding must not split its triangles
    return meshes._spawn_mesh_geom_from_mesh(prim_path, cfg, trimesh.Trimesh(points, faces, process=False), translation, orientation)


class ClothSolver(VBDSolver):
    solver_class = ClothVBD


@configclass
class ClothSolverCfg(VBDSolverCfg):
    class_type: type | str = ClothSolver
    global_iterations: int = 40
    """Conjugate-gradient iterations over the whole cloth per step."""
    contact_stiffness: float = 0.0
    """Stiffness of a contact between the cloth and a body [N/m]."""
    contact_damping: float = 0.0
    """Damping of such a contact [N s/m]."""
    slide: bool = False
    """Cloth lying on a table: the global solve also moves the points in contact, along the surface."""
    friction: dict | None = None
    """Friction coefficient by part of a shape's path."""
    feed_grip: float = 0.0
    """Friction with which a sewing machine transports the cloth [N/m^2]."""
    feed_size: tuple = (0.0, 0.0)
    """Half the size of the transported area [m]."""
    feed_density: float = 1.0
    """Weight of the cloth [kg/m^2]."""


@configclass
class CottonLiftEnvCfg(FrankaClothEnvCfg):
    """The accurate cloth of the live view."""

    def __post_init__(self):
        super().__post_init__()
        self.use_cotton(round(WIDTH / EDGE), int(GLOBAL), int(SWEEPS), bool(SELF))

    def use_cotton(self, columns: int, global_iterations: int, sweeps: int, self_contact: bool):
        """columns: triangles across the width of the cloth."""
        self.scene = resolve_presets(self.scene)
        cloth = self.scene.deformable
        cloth.spawn.func = spawn_cloth
        cloth.spawn.size = (WIDTH, HEIGHT)
        cloth.init_state.pos = (0.4, 0.0, HEIGHT / 2 + 0.002)
        cloth.spawn.edge_refinement = float(columns)
        # The bending energy of a hinge grows with its length but not with 1/spacing, so the coefficient depends on
        # the mesh: a sheet of even triangles with side a has the stiffness 0.866 * a * edge_ke.
        bending = WEIGHT * 9.81 * BENDING_LENGTH**3 / (0.866 * WIDTH / columns)
        cloth.spawn.physics_material = NewtonSurfaceDeformableBodyMaterialCfg(
            density=WEIGHT, particle_radius=0.002, tri_ke=STRETCH, tri_ka=STRETCH, tri_kd=1e-3, edge_ke=bending, edge_kd=0.01 * bending)
        self.events.reset_deformable.params["clear_gap_range"] = GAP
        physics = self.sim.physics = resolve_presets(self.sim.physics)
        physics.soft_contact_cfg.soft_contact_mu = FRICTION
        soft = next(entry for entry in physics.solver_cfg.entries if entry.name == "soft")
        contact = CONTACT * WIDTH * HEIGHT / len(cloth_mesh(WIDTH, HEIGHT, WIDTH / columns)[0])
        soft.solver_cfg = ClothSolverCfg(
            iterations=sweeps, global_iterations=global_iterations, contact_stiffness=contact, contact_damping=DAMPING * contact,
            rigid_body_particle_contact_buffer_size=4096,
            particle_enable_self_contact=self_contact, particle_self_contact_radius=0.002, particle_self_contact_margin=REACH,
            particle_collision_detection_interval=int(CHECK), particle_rest_shape_contact_exclusion_radius=REACH,
            particle_vertex_contact_buffer_size=int(BUFFER), particle_edge_contact_buffer_size=int(2 * BUFFER))


@configclass
class CottonLiftTrainEnvCfg(CottonLiftEnvCfg):
    """The same fabric on a coarse mesh, for many robots at once. The policy sees 20 points of the cloth, however many there are."""

    def __post_init__(self):
        FrankaClothEnvCfg.__post_init__(self)
        self.use_cotton(COARSE, int(TRAIN[0]), int(TRAIN[1]), False)


@configclass
class CottonLiftPPORunnerCfg(FrankaClothPPORunnerCfg):
    experiment_name = "lift_cotton"


for name, config in (("Isaac-Lift-Cotton-Franka", "CottonLiftEnvCfg"), ("Isaac-Lift-Cotton-Franka-Train", "CottonLiftTrainEnvCfg")):
    gym.register(
        id=name, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:{config}", "rsl_rl_cfg_entry_point": f"{__name__}:CottonLiftPPORunnerCfg", "default_agent": "rsl_rl"},
    )
