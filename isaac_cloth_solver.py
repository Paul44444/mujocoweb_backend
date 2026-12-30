"""Cloth solver for fine meshes: Newton's VBD plus one global implicit solve per step.

VBD moves one point at a time, so on a fine mesh it needs thousands of sweeps before a cloth stops
looking too soft and too stretchy. Here every step first solves the whole cloth at once: a Newton
step on VBD's own energy (stretch, bending, damping, inertia) by conjugate gradients, separately for each
environment. Points in contact are held during that solve; they belong to the VBD sweeps before and after it.
Letting them take part made resting cloth jump off its support.

Two additions for cloth that lies flat on a table (all of it in contact): with ``slide`` the points in contact
take part along the surface, including friction, and only their distance to it stays with the sweeps; and a sewing
machine can transport the cloth at one spot per environment (``feed``).
"""
import warp as wp
from newton.solvers import SolverVBD


@wp.func
def hinge(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    n1 = wp.cross(x2 - x0, x3 - x0)
    n2 = wp.cross(x3 - x1, x2 - x1)
    e = x3 - x2
    return wp.atan2(wp.dot(wp.cross(wp.normalize(n1), wp.normalize(n2)), wp.normalize(e)), wp.dot(wp.normalize(n1), wp.normalize(n2)))


@wp.kernel(enable_backward=False)
def triangles(x: wp.array[wp.vec3], before: wp.array[wp.vec3], tri: wp.array2d[wp.int32], pose: wp.array[wp.mat22],
              material: wp.array2d[float], area: wp.array[float], dt: float,
              f0: wp.array[wp.vec3], f1: wp.array[wp.vec3], stress: wp.array[wp.vec3],
              gradient: wp.array[wp.vec3], diagonal: wp.array[wp.mat33]):
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    d = pose[t]
    mu, lam, damp = material[t, 0], material[t, 1], material[t, 2]
    a = (x[j] - x[i]) * d[0, 0] + (x[k] - x[i]) * d[1, 0]
    b = (x[j] - x[i]) * d[0, 1] + (x[k] - x[i]) * d[1, 1]
    pa = (before[j] - before[i]) * d[0, 0] + (before[k] - before[i]) * d[1, 0]
    pb = (before[j] - before[i]) * d[0, 1] + (before[k] - before[i]) * d[1, 1]
    c = wp.vec3(wp.dot(a, a), wp.dot(b, b), wp.dot(a, b))  # C = F^T F as (00, 11, 01)
    old = wp.vec3(wp.dot(pa, pa), wp.dot(pb, pb), wp.dot(pa, pb))
    J = wp.sqrt(wp.max(c[0] * c[1] - c[2] * c[2], 1e-12))
    # second Piola-Kirchhoff stress of VBD's stable Neo-Hookean membrane, plus its damping
    s = ((lam + mu) * (J - 1.0) - mu) / J
    S = wp.vec3(mu + s * c[1], mu + s * c[0], -s * c[2]) + (c - old) * (2.0 * damp / dt)
    # only tension stiffens the cloth sideways: keep the positive part of the stress
    mean = 0.5 * (S[0] + S[1])
    half = 0.5 * (S[0] - S[1])
    radius = wp.sqrt(half * half + S[2] * S[2])
    high = wp.max(mean + radius, 0.0)
    low = wp.max(mean - radius, 0.0)
    ratio = 0.0
    if radius > 1e-9:
        ratio = 0.5 * (high - low) / radius
    T = wp.vec3(0.5 * (high + low) + ratio * half, 0.5 * (high + low) - ratio * half, ratio * S[2])
    f0[t] = a
    f1[t] = b
    stress[t] = T
    A = area[t]
    p0 = (a * S[0] + b * S[2]) * A
    p1 = (a * S[2] + b * S[1]) * A
    g1 = p0 * d[0, 0] + p1 * d[0, 1]
    g2 = p0 * d[1, 0] + p1 * d[1, 1]
    wp.atomic_add(gradient, j, g1)
    wp.atomic_add(gradient, k, g2)
    wp.atomic_sub(gradient, i, g1 + g2)
    shear = 2.0 * mu + 4.0 * damp / dt
    for corner in range(3):
        u = -d[0, 0] - d[1, 0]
        v = -d[0, 1] - d[1, 1]
        if corner == 1:
            u = 1.0 * d[0, 0]
            v = 1.0 * d[0, 1]
        elif corner == 2:
            u = 1.0 * d[1, 0]
            v = 1.0 * d[1, 1]
        trace = a * u + b * v
        mixed = (a * v + b * u) * 0.7071068
        block = wp.outer(trace, trace) * lam + (wp.outer(a, a) * (u * u) + wp.outer(b, b) * (v * v) + wp.outer(mixed, mixed)) * shear
        block = block + wp.identity(n=3, dtype=float) * (T[0] * u * u + T[1] * v * v + 2.0 * T[2] * u * v)
        wp.atomic_add(diagonal, tri[t, corner], block * A)


@wp.kernel(enable_backward=False)
def hinges(x: wp.array[wp.vec3], before: wp.array[wp.vec3], edge: wp.array2d[wp.int32], rest: wp.array[float], length: wp.array[float],
           bending: wp.array2d[float], dt: float, arms: wp.array2d[wp.vec3], stiffness: wp.array[float],
           gradient: wp.array[wp.vec3], diagonal: wp.array[wp.mat33]):
    t = wp.tid()
    stiffness[t] = 0.0
    if edge[t, 0] < 0 or edge[t, 1] < 0:
        return
    x0, x1, x2, x3 = x[edge[t, 0]], x[edge[t, 1]], x[edge[t, 2]], x[edge[t, 3]]
    e = x3 - x2
    n1 = wp.cross(x2 - x0, x3 - x0)
    n2 = wp.cross(x3 - x1, x2 - x1)
    size = wp.length(e)
    s1, s2 = wp.length_sq(n1), wp.length_sq(n2)
    if size < 1e-6 or wp.min(s1, s2) < 1e-4 * size * size * size * size:
        return
    theta = hinge(x0, x1, x2, x3)
    moved = theta - hinge(before[edge[t, 0]], before[edge[t, 1]], before[edge[t, 2]], before[edge[t, 3]])
    if moved > 3.14159265:
        moved -= 6.2831853
    elif moved < -3.14159265:
        moved += 6.2831853
    h1, h2 = n1 / s1, n2 / s2
    q0 = -h1 * size
    q1 = -h2 * size
    q2 = (h1 * wp.dot(x3 - x0, e) + h2 * wp.dot(x3 - x1, e)) / size
    q3 = -(h1 * wp.dot(x2 - x0, e) + h2 * wp.dot(x2 - x1, e)) / size
    k = (bending[t, 0] + bending[t, 1] / dt) * length[t]
    pull = (bending[t, 0] * (theta - rest[t]) + bending[t, 1] * moved / dt) * length[t]
    stiffness[t] = k
    for corner in range(4):
        q = q0
        if corner == 1:
            q = q1
        elif corner == 2:
            q = q2
        elif corner == 3:
            q = q3
        arms[t, corner] = q
        wp.atomic_add(gradient, edge[t, corner], q * pull)
        wp.atomic_add(diagonal, edge[t, corner], wp.outer(q, q) * k)


@wp.kernel(enable_backward=False)
def triangle_product(p: wp.array[wp.vec3], tri: wp.array2d[wp.int32], pose: wp.array[wp.mat22], material: wp.array2d[float], area: wp.array[float],
                     dt: float, f0: wp.array[wp.vec3], f1: wp.array[wp.vec3], stress: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    d = pose[t]
    a, b, T = f0[t], f1[t], stress[t]
    da = (p[j] - p[i]) * d[0, 0] + (p[k] - p[i]) * d[1, 0]
    db = (p[j] - p[i]) * d[0, 1] + (p[k] - p[i]) * d[1, 1]
    e0, e1, e2 = wp.dot(a, da), wp.dot(b, db), 0.5 * (wp.dot(a, db) + wp.dot(b, da))
    shear = 2.0 * material[t, 0] + 4.0 * material[t, 2] / dt
    trace = material[t, 1] * (e0 + e1)
    s0, s1, s2 = trace + shear * e0, trace + shear * e1, shear * e2
    p0 = (a * s0 + b * s2 + da * T[0] + db * T[2]) * area[t]
    p1 = (a * s2 + b * s1 + da * T[2] + db * T[1]) * area[t]
    g1 = p0 * d[0, 0] + p1 * d[0, 1]
    g2 = p0 * d[1, 0] + p1 * d[1, 1]
    wp.atomic_add(out, j, g1)
    wp.atomic_add(out, k, g2)
    wp.atomic_sub(out, i, g1 + g2)


@wp.kernel(enable_backward=False)
def hinge_product(p: wp.array[wp.vec3], edge: wp.array2d[wp.int32], arms: wp.array2d[wp.vec3], stiffness: wp.array[float], out: wp.array[wp.vec3]):
    t = wp.tid()
    if stiffness[t] == 0.0:
        return
    turn = 0.0
    for corner in range(4):
        turn += wp.dot(arms[t, corner], p[edge[t, corner]])
    for corner in range(4):
        wp.atomic_add(out, edge[t, corner], arms[t, corner] * (turn * stiffness[t]))


@wp.kernel(enable_backward=False)
def begin(x: wp.array[wp.vec3], inertia: wp.array[wp.vec3], contact: wp.array[wp.mat33],
          force: wp.array[wp.vec3], slide: bool,
          mass: wp.array[float], inverse_mass: wp.array[float], flags: wp.array[wp.int32], world: wp.array[wp.int32], dt: float,
          gradient: wp.array[wp.vec3], diagonal: wp.array[wp.mat33], inverse: wp.array[wp.mat33],
          step: wp.array[wp.vec3], r: wp.array[wp.vec3], p: wp.array[wp.vec3], rz: wp.array[float]):
    i = wp.tid()
    step[i] = wp.vec3(0.0)
    r[i] = wp.vec3(0.0)
    p[i] = wp.vec3(0.0)
    inverse[i] = wp.mat33(0.0)
    touching = wp.trace(contact[i]) != 0.0
    if inverse_mass[i] == 0.0 or not flags[i] & 1 or (touching and not slide):
        return
    m = mass[i] / (dt * dt)
    r[i] = -gradient[i] - (x[i] - inertia[i]) * m
    whole = diagonal[i] + wp.identity(n=3, dtype=float) * m
    if touching:
        # The contact is by far stiffest along its normal; move only across it.
        h = contact[i] / wp.trace(contact[i])
        h = h * h
        h = h * h
        h = h * h
        n = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
        if h[1, 1] > h[0, 0] and h[1, 1] >= h[2, 2]:
            n = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
        elif h[2, 2] > h[0, 0]:
            n = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
        n = wp.normalize(n)
        a = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(n[0]) > 0.7:
            a = wp.vec3(0.0, 1.0, 0.0)
        a = wp.normalize(a - n * wp.dot(a, n))
        b = wp.cross(n, a)
        whole = whole + contact[i]
        block = wp.inverse(wp.mat22(wp.dot(a, whole * a), wp.dot(a, whole * b), wp.dot(b, whole * a), wp.dot(b, whole * b)))
        inverse[i] = wp.outer(a, a) * block[0, 0] + wp.outer(a, b) * block[0, 1] + wp.outer(b, a) * block[1, 0] + wp.outer(b, b) * block[1, 1]
        r[i] = r[i] + force[i]
    else:
        inverse[i] = wp.inverse(whole)
    p[i] = inverse[i] * r[i]
    wp.atomic_add(rz, wp.max(world[i], 0), wp.dot(r[i], p[i]))


@wp.kernel(enable_backward=False)
def finish_product(p: wp.array[wp.vec3], contact: wp.array[wp.mat33], mass: wp.array[float], inverse: wp.array[wp.mat33], world: wp.array[wp.int32],
                   dt: float, out: wp.array[wp.vec3], pq: wp.array[float]):
    i = wp.tid()
    if wp.trace(inverse[i]) == 0.0:
        out[i] = wp.vec3(0.0)
        return
    out[i] = out[i] + p[i] * (mass[i] / (dt * dt)) + contact[i] * p[i]
    wp.atomic_add(pq, wp.max(world[i], 0), wp.dot(p[i], out[i]))


@wp.kernel(enable_backward=False)
def advance(p: wp.array[wp.vec3], q: wp.array[wp.vec3], inverse: wp.array[wp.mat33], world: wp.array[wp.int32], rz: wp.array[float], pq: wp.array[float],
            step: wp.array[wp.vec3], r: wp.array[wp.vec3], after: wp.array[float]):
    i = wp.tid()
    w = wp.max(world[i], 0)
    if pq[w] <= 1e-30:
        return
    alpha = rz[w] / pq[w]
    step[i] = step[i] + p[i] * alpha
    r[i] = r[i] - q[i] * alpha
    wp.atomic_add(after, w, wp.dot(r[i], inverse[i] * r[i]))


@wp.kernel(enable_backward=False)
def turn(r: wp.array[wp.vec3], inverse: wp.array[wp.mat33], world: wp.array[wp.int32], rz: wp.array[float], after: wp.array[float], p: wp.array[wp.vec3],
         q: wp.array[wp.vec3]):
    i = wp.tid()
    q[i] = wp.vec3(0.0)
    w = wp.max(world[i], 0)
    beta = 0.0
    if rz[w] > 1e-30:
        beta = after[w] / rz[w]
    p[i] = inverse[i] * r[i] + p[i] * beta


@wp.kernel(enable_backward=False)
def next_round(rz: wp.array[float], after: wp.array[float], pq: wp.array[float]):
    w = wp.tid()
    rz[w] = after[w]
    after[w] = 0.0
    pq[w] = 0.0


@wp.kernel(enable_backward=False)
def move(step: wp.array[wp.vec3], limit: float, displacement: wp.array[wp.vec3]):
    i = wp.tid()
    size = wp.length(step[i])
    if not wp.isfinite(size):
        return
    displacement[i] = displacement[i] + step[i] * wp.min(1.0, limit / wp.max(size, 1e-12))


@wp.kernel(enable_backward=False)
def start(before: wp.array[wp.vec3], velocity: wp.array[wp.vec3], inverse_mass: wp.array[float], dt: float,
                  reference: wp.array[wp.vec3], displacement: wp.array[wp.vec3], x: wp.array[wp.vec3]):
    i = wp.tid()
    at = before[i]
    if inverse_mass[i] > 0.0:
        at = at + velocity[i] * dt
    displacement[i] = at - reference[i]
    x[i] = at


@wp.kernel(enable_backward=False)
def transport(x: wp.array[wp.vec3], before: wp.array[wp.vec3], inertia: wp.array[wp.vec3], mass: wp.array[float], inverse_mass: wp.array[float],
              world: wp.array[wp.int32], foot: wp.array[wp.vec3], velocity: wp.array[wp.vec3], size: wp.vec2, grip: float, density: float, dt: float,
              new_mass: wp.array[float], new_inertia: wp.array[wp.vec3]):
    """Presser foot and feed dogs: friction of at most ``grip`` [N/m^2] towards the feed velocity, on the cloth under the foot.

    Written as a heavier point with a shifted rest position, which is the same quadratic energy as the implicit friction."""
    i = wp.tid()
    new_mass[i] = mass[i]
    new_inertia[i] = inertia[i]
    w = wp.max(world[i], 0)
    d = before[i] - foot[w]
    inside = wp.clamp(1.5 - wp.abs(d[0]) / size[0], 0.0, 1.0) * wp.clamp(1.5 - wp.abs(d[1]) / size[1], 0.0, 1.0)
    if inverse_mass[i] == 0.0 or inside == 0.0 or d[2] > 0.01:
        return
    goal = before[i] + velocity[w] * dt
    slip = x[i] - goal
    slip = wp.vec3(slip[0], slip[1], 0.0)
    extra = grip * inside * mass[i] / density / wp.max(wp.length(slip), 0.005 * dt) * dt * dt
    new_mass[i] = mass[i] + extra
    new_inertia[i] = (inertia[i] * mass[i] + goal * extra) / (mass[i] + extra)


class ClothVBD(SolverVBD):
    """SolverVBD with ``global_iterations`` conjugate-gradient iterations after the first sweep of each step."""

    def __init__(self, model, *, global_iterations: int = 40, global_step_limit: float = 0.002, contact_stiffness: float = 0.0, contact_damping: float = 0.0,
                 slide: bool = False, friction: dict | None = None, feed_grip: float = 0.0, feed_size: tuple = (0.0, 0.0), feed_density: float = 1.0, **options):
        # [N/m] and [N s/m] of every contact between the cloth and a body; 0: Newton's mean of both materials.
        self.contact_stiffness, self.contact_damping = contact_stiffness, contact_damping
        super().__init__(model, **options)
        # The limit only concerns the correction of the predicted position; 2 mm in 1/240 s are twelve times gravity.
        self.global_iterations, self.global_step_limit = global_iterations, global_step_limit
        self._first_sweep = False
        n, worlds = model.particle_count, max(1, model.world_count)
        self.slide = slide
        # Friction per shape (part of its path: coefficient); the contact uses the geometric mean with the cloth's.
        if friction:
            values = model.shape_material_mu.numpy()
            for index, label in enumerate(model.shape_label):
                values[index] = next((value for part, value in friction.items() if part in label), values[index])
            model.shape_material_mu.assign(values)
        self.feed_grip, self.feed_size, self.feed_density = feed_grip, wp.vec2(*feed_size), feed_density
        with wp.ScopedDevice(self.device):
            self.feed_foot, self.feed_velocity = wp.zeros(worlds, dtype=wp.vec3), wp.zeros(worlds, dtype=wp.vec3)
            self._feed_mass, self._feed_inertia = wp.zeros(n, dtype=float), wp.zeros(n, dtype=wp.vec3)
        ClothVBD.latest = self  # the sewing task sets the feed here
        with wp.ScopedDevice(self.device):
            self._gradient, self._step, self._r, self._p, self._q = (wp.zeros(n, dtype=wp.vec3) for _ in range(5))
            self._diagonal, self._inverse = (wp.zeros(n, dtype=wp.mat33) for _ in range(2))
            self._f0, self._f1, self._stress = (wp.zeros(model.tri_count, dtype=wp.vec3) for _ in range(3))
            self._arms, self._stiffness = wp.zeros((model.edge_count, 4), dtype=wp.vec3), wp.zeros(model.edge_count, dtype=float)
            self._rz, self._after, self._pq = (wp.zeros(worlds, dtype=float) for _ in range(3))

    def _refresh_body_particle_contact_state(self, contacts, refresh):
        super()._refresh_body_particle_contact_state(contacts, refresh)
        if self.contact_stiffness and self.body_particle_contact_material_ke.shape[0]:
            self.body_particle_contact_material_ke.fill_(self.contact_stiffness)
            self.body_particle_contact_material_kd.fill_(self.contact_damping)

    def _initialize_particles(self, state_in, state_out, contacts, dt):
        super()._initialize_particles(state_in, state_out, contacts, dt)
        self._first_sweep = bool(self.global_iterations and self.model.particle_count)
        if self._first_sweep:
            # VBD starts from free fall, i.e. inside whatever the cloth lies on, and never quite comes back: a resting cloth
            # flutters. The global solve brings in gravity itself, so start from the last position moved on by the velocity.
            wp.launch(start, dim=self.model.particle_count, inputs=[self.particle_q_prev, state_in.particle_qd, self.model.particle_inv_mass, dt,
                      self.pos_prev_collision_detection, self.particle_displacements, state_in.particle_q], device=self.device)
            self._penetration_free_truncation(state_in, contacts)

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt, *args, **options):
        if not self.feed_grip:
            return self._sweep(state_in, state_out, contacts, dt, *args, **options)
        m, mass, inertia = self.model, self.model.particle_mass, self.inertia
        wp.launch(transport, dim=m.particle_count, inputs=[state_in.particle_q, self.particle_q_prev, inertia, mass, m.particle_inv_mass, m.particle_world,
                  self.feed_foot, self.feed_velocity, self.feed_size, self.feed_grip, self.feed_density, dt, self._feed_mass, self._feed_inertia], device=self.device)
        m.particle_mass, self.inertia = self._feed_mass, self._feed_inertia
        try:
            self._sweep(state_in, state_out, contacts, dt, *args, **options)
        finally:
            m.particle_mass, self.inertia = mass, inertia

    def _sweep(self, state_in, state_out, contacts, dt, *args, **options):
        super()._solve_particle_iteration(state_in, state_out, contacts, dt, *args, **options)
        if self._first_sweep:
            self._first_sweep = False
            self._solve_whole_cloth(state_in, contacts, dt)
            wp.copy(state_out.particle_q, state_in.particle_q)

    def _solve_whole_cloth(self, state, contacts, dt):
        m, n, x = self.model, self.model.particle_count, state.particle_q
        for buffer in (self._gradient, self._diagonal, self._rz, self._q, self._pq, self._after):
            buffer.zero_()
        membrane = [m.tri_indices, m.tri_poses, m.tri_materials, m.tri_areas, dt]
        wp.launch(triangles, dim=m.tri_count, inputs=[x, self.particle_q_prev, *membrane, self._f0, self._f1, self._stress, self._gradient, self._diagonal], device=self.device)
        wp.launch(hinges, dim=m.edge_count, inputs=[x, self.particle_q_prev, m.edge_indices, m.edge_rest_angle, m.edge_rest_length, m.edge_bending_properties, dt,
                  self._arms, self._stiffness, self._gradient, self._diagonal], device=self.device)
        wp.launch(begin, dim=n, inputs=[x, self.inertia, self.particle_hessians, self.particle_forces, self.slide, m.particle_mass, m.particle_inv_mass, m.particle_flags,
                  m.particle_world, dt, self._gradient, self._diagonal, self._inverse, self._step, self._r, self._p, self._rz], device=self.device)
        for _ in range(self.global_iterations):
            wp.launch(triangle_product, dim=m.tri_count, inputs=[self._p, *membrane, self._f0, self._f1, self._stress, self._q], device=self.device)
            wp.launch(hinge_product, dim=m.edge_count, inputs=[self._p, m.edge_indices, self._arms, self._stiffness, self._q], device=self.device)
            wp.launch(finish_product, dim=n, inputs=[self._p, self.particle_hessians, m.particle_mass, self._inverse, m.particle_world, dt, self._q, self._pq], device=self.device)
            wp.launch(advance, dim=n, inputs=[self._p, self._q, self._inverse, m.particle_world, self._rz, self._pq, self._step, self._r, self._after], device=self.device)
            wp.launch(turn, dim=n, inputs=[self._r, self._inverse, m.particle_world, self._rz, self._after, self._p, self._q], device=self.device)
            wp.launch(next_round, dim=self._rz.shape[0], inputs=[self._rz, self._after, self._pq], device=self.device)
        wp.launch(move, dim=n, inputs=[self._step, self.global_step_limit, self.particle_displacements], device=self.device)
        self._penetration_free_truncation(state, contacts)
