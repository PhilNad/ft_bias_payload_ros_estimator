import math

import numpy as np

# Order of h in theta = [m, mc_x, mc_y, mc_z, Ixx, Ixy, Ixz, Iyy, Iyz, Izz].
H_INDEX = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]

# The sensor is moving when its estimated linear speed exceeds MOVING_LINEAR or its angular speed
# exceeds MOVING_ANGULAR, continuously for at least MOVING_TIME.
MOVING_LINEAR = 0.005   # m/s
MOVING_ANGULAR = 0.02   # rad/s
MOVING_TIME = 0.3       # s


# ---------------------------------------------------------------------------------------------
# Stage 1: joint state estimation
# ---------------------------------------------------------------------------------------------

class JointKF:
    """Triple-integrator Kalman filter per joint, observing q and dq.

    All joints are filtered together as a batch of independent 3-state filters. `meas_sd` is
    (n, 2): the standard deviations of the measured q and
    dq; `jerk_psd` is (n,): Q_j. The filter starts at [q0, dq0, 0] with
    P = diag(sd_q^2, sd_dq^2, 1).
    """

    def __init__(self, q0, dq0, jerk_psd, meas_sd):
        q0 = np.asarray(q0, dtype=float)
        dq0 = np.asarray(dq0, dtype=float)
        meas_sd = np.asarray(meas_sd, dtype=float)
        n = q0.shape[0]
        self.jerk_psd = np.asarray(jerk_psd, dtype=float)
        self.x = np.stack([q0, dq0, np.zeros(n)], axis=1)                   # (n, 3)
        self.P = np.zeros((n, 3, 3))
        self.P[:, 0, 0], self.P[:, 1, 1], self.P[:, 2, 2] = meas_sd[:, 0] ** 2, meas_sd[:, 1] ** 2, 1.0
        self.R = np.zeros((n, 2, 2))
        self.R[:, 0, 0], self.R[:, 1, 1] = meas_sd[:, 0] ** 2, meas_sd[:, 1] ** 2

    @property
    def estimate(self):
        """The current filtered (q, dq, ddq), each (n,)."""
        return self.x[:, 0].copy(), self.x[:, 1].copy(), self.x[:, 2].copy()

    def step(self, dt, q, dq):
        """Predict over dt and correct with the measured q, dq.

        A sample with dt <= 0 is ignored (the state is left unchanged). Returns (q, dq, ddq).
        """
        if dt > 0:
            x, P = self.x, self.P
            A = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
            Qd = np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                           [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                           [dt**3 / 6, dt**2 / 2, dt]])
            x = x @ A.T
            P = A @ P @ A.T + self.jerk_psd[:, None, None] * Qd
            S = P[:, :2, :2] + self.R
            K = P[:, :, :2] @ np.linalg.inv(S)                              # (n, 3, 2)
            e = np.stack([np.asarray(q, dtype=float), np.asarray(dq, dtype=float)], axis=1) - x[:, :2]
            x = x + (K @ e[:, :, None])[:, :, 0]
            P = P - K @ P[:, :2, :]
            self.x, self.P = x, P
        return self.estimate


# ---------------------------------------------------------------------------------------------
# Stage 2: sensor-frame kinematics
# ---------------------------------------------------------------------------------------------

def skew(v):
    """Batched skew-symmetric matrices, (..., 3) -> (..., 3, 3)."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def sensor_kinematics(screws, M, q, dq, ddq, gravity):
    """Pose, and sensor-frame kinematics, for a batch of joint states.

    The spatial twist is V_s = J dq and its derivative J ddq + (H dq) dq, where the second term
    is sum_i ad(V_{<i}) J_i dq_i with V_{<i} the twist of the links before joint i. Both are then
    moved to the sensor frame with Ad(T^-1), which holds for the derivative too because
    ad(V) V = 0. Returns R (N,3,3), p (N,3), and the sensor-frame gravity, linear velocity and
    linear acceleration of the sensor origin, angular velocity and angular acceleration (each
    (N,3)).
    """
    N, n = q.shape
    R = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    p = np.zeros((N, 3))
    V = np.zeros((N, 6))
    dV = np.zeros((N, 6))
    for i in range(n):
        w_i, v_i = screws[i, :3], screws[i, 3:]
        # Column i of the space Jacobian: Ad(T_1 ... T_{i-1}) S_i.
        jw = R @ w_i
        jv = np.cross(p, jw) + R @ v_i
        s_w, s_v = jw * dq[:, i:i + 1], jv * dq[:, i:i + 1]
        # (H dq) dq contribution of joint i: ad(V_{<i}) (J_i dq_i).
        dV[:, :3] += np.cross(V[:, :3], s_w) + jw * ddq[:, i:i + 1]
        dV[:, 3:] += np.cross(V[:, 3:], s_w) + np.cross(V[:, :3], s_v) + jv * ddq[:, i:i + 1]
        V[:, :3] += s_w
        V[:, 3:] += s_v
        # Accumulate T_1 ... T_i with exp([S_i] q_i).
        W = skew(w_i)
        th = q[:, i][:, None, None]
        Ri = np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * (W @ W)
        Gi = np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * (W @ W)
        p = p + np.einsum("nij,nj->ni", R, Gi @ v_i)
        R = R @ Ri
    p = p + R @ M[:3, 3]
    R = R @ M[:3, :3]

    Rt = np.transpose(R, (0, 2, 1))
    omega = np.einsum("nij,nj->ni", Rt, V[:, :3])
    v_body = np.einsum("nij,nj->ni", Rt, V[:, 3:] + np.cross(V[:, :3], p))
    alpha = np.einsum("nij,nj->ni", Rt, dV[:, :3])
    dv_body = np.einsum("nij,nj->ni", Rt, dV[:, 3:] + np.cross(dV[:, :3], p))
    accel = dv_body + np.cross(omega, v_body)
    g = np.einsum("nij,j->ni", Rt, gravity)
    return R, p, g, v_body, accel, omega, alpha


def sensor_kinematics_single(screws, M, q, dq, ddq, gravity):
    """`sensor_kinematics` for one joint state q, dq, ddq (n,), with the same equations in plain
    floats (faster than numpy for a single sample). Returns the same values without the batch
    axis."""
    def mv(A, x):                   # A x
        return [A[0][0] * x[0] + A[0][1] * x[1] + A[0][2] * x[2],
                A[1][0] * x[0] + A[1][1] * x[1] + A[1][2] * x[2],
                A[2][0] * x[0] + A[2][1] * x[1] + A[2][2] * x[2]]

    def mm(A, B):                   # A B
        return list(zip(*[mv(A, column) for column in zip(*B)]))

    def cross(a, b):                # a x b
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def add(*vectors):
        return [sum(components) for components in zip(*vectors)]

    def scale(a, k):
        return [a[0] * k, a[1] * k, a[2] * k]

    # Base frame: pose (R, p) after joint i, spatial twist V and its derivative dV.
    R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    p = V_w = V_v = dV_w = dV_v = [0.0, 0.0, 0.0]
    joints = zip(screws.tolist(), *(np.asarray(x, dtype=float).tolist() for x in (q, dq, ddq)))
    for (wx, wy, wz, *v_i), th, dq_i, ddq_i in joints:
        # Column i of the space Jacobian, and its twist J_i dq_i.
        jw = mv(R, [wx, wy, wz])
        jv = add(cross(p, jw), mv(R, v_i))
        s_w, s_v = scale(jw, dq_i), scale(jv, dq_i)
        # dV += ad(V) (J_i dq_i) + J_i ddq_i, then V += J_i dq_i.
        dV_w = add(dV_w, cross(V_w, s_w), scale(jw, ddq_i))
        dV_v = add(dV_v, cross(V_v, s_w), cross(V_w, s_v), scale(jv, ddq_i))
        V_w, V_v = add(V_w, s_w), add(V_v, s_v)
        # Pose times exp([S_i] q_i), with W = [omega_i].
        W = [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]]
        WW = mm(W, W)
        s, c = math.sin(th), math.cos(th)
        p = add(p, mv(R, add(scale(v_i, th), scale(mv(W, v_i), 1 - c),
                             scale(mv(WW, v_i), th - s))))
        R = mm(R, [[(r == k) + s * W[r][k] + (1 - c) * WW[r][k] for k in range(3)]
                   for r in range(3)])
    p = add(p, mv(R, M[:3, 3].tolist()))
    R = mm(R, M[:3, :3].tolist())
    # To the sensor frame.
    Rt = list(zip(*R))
    omega = mv(Rt, V_w)
    v_body = mv(Rt, add(V_v, cross(V_w, p)))
    alpha = mv(Rt, dV_w)
    accel = add(mv(Rt, add(dV_v, cross(dV_w, p))), cross(omega, v_body))
    g = mv(Rt, np.asarray(gravity, dtype=float).tolist())
    return tuple(np.array(x) for x in (R, p, g, v_body, accel, omega, alpha))


def data_matrices(g, a, w, al):
    """Batched 6x10 data matrices D such that the payload wrench is D theta.
    """
    a = a - g # Total linear acceleration
    ax, ay, az = a.T
    wx, wy, wz = w.T
    bx, by, bz = al.T
    z = np.zeros_like(ax)
    rows = [
        [ax, -wy**2 - wz**2, wx * wy - bz, wx * wz + by, z, z, z, z, z, z],
        [ay, wx * wy + bz, -wx**2 - wz**2, wy * wz - bx, z, z, z, z, z, z],
        [az, wx * wz - by, wy * wz + bx, -wy**2 - wx**2, z, z, z, z, z, z],
        [z, z, az, -ay, bx, by - wx * wz, bz + wx * wy, -wy * wz, wy**2 - wz**2, wy * wz],
        [z, -az, z, ax, wx * wz, bx + wy * wz, wz**2 - wx**2, by, bz - wx * wy, -wx * wz],
        [z, ay, -ax, z, -wx * wy, wx**2 - wy**2, bx - wy * wz, wx * wy, by + wx * wz, bz],
    ]
    return np.moveaxis(np.array(rows), -1, 0)


def data_error_variances(cov_sigma_d):
    """V (6x10) from the 36 non-zero variances listed in column-stacked order."""
    nonzero = np.ones((6, 10), dtype=bool)
    nonzero[0:3, 4:10] = False
    nonzero[3, [0, 1]] = nonzero[4, [0, 2]] = nonzero[5, [0, 3]] = False
    V = np.zeros(60)
    V[np.flatnonzero(nonzero.flatten(order="F"))] = cov_sigma_d
    return V.reshape((6, 10), order="F")


# ---------------------------------------------------------------------------------------------
# Stage 3: bias, drift and payload estimation
# ---------------------------------------------------------------------------------------------

class BiasPayloadKF:
    """Kalman filter of the sensor bias, its drift, and the payload inertial parameters.

    State x = [delta (10), phi (10), b (6), b_dot (6)]: the correction delta to the configured
    gripper parameters theta_0, the object parameters phi, the bias b and its drift rate b_dot.
    The payload is theta = theta_0 + delta + gamma phi, with gamma = 1 while an object is held.
    delta and phi are constant; b integrates b_dot, a random walk of intensity Q_b. The
    measurement is y = w - D theta_0 = [D, gamma D, I, 0] x, with a diagonal covariance R that
    accounts for the sensor noise and for the error of the data matrix D.

    Call once per wrench sample: `predict(dt)` (except on the first sample), `on_grasp()` when
    gamma rises from 0 to 1, then `update(w, D, held)` while the sensor moves (`MotionGate`).

    Arguments: theta0 (10,); x0 (32,); P0 (32,) diagonal or (32, 32); Qb (6,) the diagonal of
    Q_b; s (6,) the sensor noise variances s_i; V (6, 10) the data-matrix error variances v_ij;
    object_prior_mean (10,) and object_prior_cov (10,) diagonal or (10, 10): the prior of phi
    applied at every grasp.
    """

    def __init__(self, theta0, x0, P0, Qb, s, V, object_prior_mean, object_prior_cov):
        self.theta0 = np.array(theta0, dtype=float)
        self.mu_o = np.array(object_prior_mean, dtype=float)
        self.Sigma_o = _as_matrix(object_prior_cov, 10)
        self.Qb = _as_matrix(Qb, 6)
        self.s = np.array(s, dtype=float)
        self.V = np.array(V, dtype=float)
        self.x = np.array(x0, dtype=float)
        self.P = _as_matrix(P0, 32)
        self._I32 = np.eye(32)
        if self.x.shape != (32,) or self.theta0.shape != (10,) or self.mu_o.shape != (10,):
            raise ValueError("x0 must have 32 entries, theta0 and object_prior_mean 10")
        if self.s.shape != (6,) or self.V.shape != (6, 10):
            raise ValueError("s must have 6 entries and V be 6x10")

    def predict(self, dt):
        """Prediction over dt. Only the bias block moves: b += dt b_dot, with noise from Q_b."""
        x, P, Qb = self.x, self.P, self.Qb
        x[20:26] += dt * x[26:32]
        A = self._I32.copy()
        A[20:26, 26:32] = dt * np.eye(6)
        P = A @ P @ A.T
        P[20:26, 20:26] += dt**3 / 3 * Qb
        P[20:26, 26:32] += dt**2 / 2 * Qb
        P[26:32, 20:26] += dt**2 / 2 * Qb
        P[26:32, 26:32] += dt * Qb
        self.P = P

    def on_grasp(self):
        """A new grasp: the object is re-estimated from its prior."""
        self.x[10:20] = self.mu_o
        self.P[10:20, :] = self.P[:, 10:20] = 0.0
        self.P[10:20, 10:20] = self.Sigma_o

    def update(self, w, D, held, s=None):
        """Correction with the measured wrench w (6,) and data matrix D (6, 10).

        `held` is the grasp state gamma (0 or 1). `s` replaces the sensor noise variances for
        this update only (the calibration initialisation passes s / N for a mean of N samples).
        """
        held = int(held)
        s = self.s if s is None else np.asarray(s, dtype=float)
        x, P = self.x, self.P
        Dk = D
        C = np.zeros((6, 32))
        C[:, 0:10] = Dk
        C[:, 10:20] = held * Dk
        C[:, 20:26] = np.eye(6)
        y = w - Dk @ self.theta0

        # R_i = s_i + sum_j v_ij (theta_j^2 + P_theta,j), with theta_j and P_theta,j the mean and
        # variance of the payload parameters theta = theta_0 + delta + gamma phi.
        theta_bar = self.theta0 + x[0:10] + held * x[10:20]
        P_theta = (np.diag(P)[0:10] + held * np.diag(P)[10:20]
                   + 2 * held * np.diag(P[0:10, 10:20]))
        R = np.diag(s + self.V @ (theta_bar**2 + P_theta))

        PCt = P @ C.T
        S = C @ PCt + R
        e = y - C @ x
        K = np.linalg.solve(S, PCt.T).T
        x = x + K @ e
        P = (self._I32 - K @ C) @ P
        P = (P + P.T) / 2   # keep P symmetric
        self.x, self.P = x, P

    # Estimates and covariances ---------------------------------------------------------------

    @property
    def sd(self):
        """Standard deviations of the 32 states."""
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))

    @property
    def theta_gripper(self):
        """theta_0 + delta."""
        return self.theta0 + self.x[0:10]

    @property
    def theta_gripper_cov(self):
        return self.P[0:10, 0:10].copy()

    @property
    def theta_object(self):
        """phi (meaningful while an object is held)."""
        return self.x[10:20].copy()

    @property
    def theta_object_cov(self):
        return self.P[10:20, 10:20].copy()

    def theta_payload(self, held):
        """theta_0 + delta + gamma phi."""
        return self.theta0 + self.x[0:10] + int(held) * self.x[10:20]

    def theta_payload_cov(self, held):
        g = int(held)
        P = self.P
        return P[0:10, 0:10] + g * (P[10:20, 10:20] + P[0:10, 10:20] + P[10:20, 0:10])

    @property
    def bias(self):
        return self.x[20:26].copy()

    @property
    def bias_cov(self):
        return self.P[20:26, 20:26].copy()

    @property
    def drift(self):
        return self.x[26:32].copy()

    @property
    def bias_drift_cov(self):
        """Covariance of [bias, drift rate]."""
        return self.P[20:32, 20:32].copy()

    def unbiased_wrench(self, w):
        """The unbiased wrench, w_u = w - b."""
        return w - self.x[20:26]

    def external_wrench(self, w, D, held):
        """The external wrench, w_e = w - b - D theta."""
        return w - self.x[20:26] - D @ self.theta_payload(held)


def _as_matrix(a, n):
    """An (n, n) float matrix from a diagonal (n,) or a full (n, n)."""
    a = np.array(a, dtype=float)
    if a.shape == (n,):
        return np.diag(a)
    if a.shape == (n, n):
        return a
    raise ValueError(f"expected {n} diagonal entries or an {n}x{n} matrix, got shape {a.shape}")


class MotionGate:
    """True where the sensor has exceeded either speed threshold for at least `min_time`.

    Stepped once per sample: a sample is fast when the linear speed is at least `linear` or the
    angular speed at least `angular`, and moving when it is fast and the latest slow sample is at
    least `min_time` older. Before any slow sample, the latest slow
    time is -inf, so a stream that starts fast is moving from its first sample.
    """

    def __init__(self, linear=MOVING_LINEAR, angular=MOVING_ANGULAR, min_time=MOVING_TIME):
        self.linear, self.angular, self.min_time = float(linear), float(angular), float(min_time)
        self.last_slow = -np.inf

    def step(self, t, v, omega):
        # Norms over a batch of one, so they round exactly as the batched norms of a whole run.
        fast = bool((np.linalg.norm(np.reshape(v, (1, 3)), axis=1)[0] >= self.linear)
                    | (np.linalg.norm(np.reshape(omega, (1, 3)), axis=1)[0] >= self.angular))
        if not fast:
            self.last_slow = max(self.last_slow, t)
        return fast and (t - self.last_slow >= self.min_time)


# ---------------------------------------------------------------------------------------------
# Derived quantities and priors
# ---------------------------------------------------------------------------------------------

def mass_com_inertia(theta):
    """Mass, CoM and inertia about the CoM (sensor axes) from batched theta (N, 10)."""
    m = theta[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = theta[:, 1:4] / m[:, None]
    I = np.zeros((len(theta), 3, 3))
    for j, (r, s) in enumerate(H_INDEX):
        I[:, r, s] = I[:, s, r] = theta[:, 4 + j]
    parallel = m[:, None, None] * (np.einsum("ni,ni->n", c, c)[:, None, None] * np.eye(3)
                                   - np.einsum("ni,nj->nij", c, c))
    return m, c, I - parallel


def point_mass(mass, com):
    """theta of a point mass at `com` (sensor frame): inertia about the sensor origin."""
    c = np.asarray(com, dtype=float)
    I = mass * (c @ c * np.eye(3) - np.outer(c, c))
    return np.r_[mass, mass * c, [I[r, s] for r, s in H_INDEX]]


def drift_process_noise(rate_force, rate_torque, tau):
    """Q_b = r^2 / tau and the initial drift variance r^2, each (6,), from drift-rate bounds r.

    The rates are given in N/min (forces) and N m/min (torques) and converted to per second;
    tau is in seconds.
    """
    r2 = np.array([rate_force] * 3 + [rate_torque] * 3) ** 2 / 60.0**2
    return r2 / tau, r2
