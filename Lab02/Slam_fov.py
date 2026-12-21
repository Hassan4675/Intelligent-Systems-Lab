"""
Lab 2: SLAM with Variable Field of View (EKF-SLAM)
--------------------------------------------------
Scenario
    A robot drives two laps around a circle inside a field of point landmarks.
    It does not know where the landmarks are. A range-bearing sensor sees a
    landmark only if it is within MAX_RANGE and inside the sensor's field of
    view (FOV), which is centred on the robot's heading.

    An Extended Kalman Filter (EKF) estimates the robot pose AND the landmark
    positions at the same time (SLAM). The experiment is repeated for different
    FOV angles to see how sensing coverage changes the quality of the map and
    of the robot's own position estimate.

Model
    State      : [x, y, theta, l1x, l1y, l2x, l2y, ...]
    Motion     : unicycle model driven by (v, w) with Gaussian control noise
    Measurement: (range, bearing) to a landmark, with Gaussian noise
    Association: landmark IDs are known (no data-association problem)
    FOV = 0    : no sensor at all -> pure dead reckoning (baseline)

Run:
    python Slam_Fov.py              # saves figures in ./results and shows them
    python Slam_Fov.py --no-show    # only save the figures
    python Slam_Fov.py --runs 20    # more Monte-Carlo runs per FOV

Requires: numpy, matplotlib
"""

import argparse
import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Wedge

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
DT = 0.1                    # time step [s]
V = 1.0                     # forward speed [m/s]
RADIUS = 8.0                # radius of the circular path [m]
LAPS = 2
STEPS = int(LAPS * 2 * math.pi * RADIUS / V / DT)

SIGMA_V = 0.1               # std of speed noise [m/s]
SIGMA_W = 0.08              # std of turn-rate noise [rad/s]
MAX_RANGE = 6.0             # sensor range [m]
SIGMA_R = 0.2               # range noise std [m]
SIGMA_B = math.radians(2)   # bearing noise std [rad]

N_LANDMARKS = 30
FOV_LIST = [0, 30, 60, 90, 120, 180, 270, 360]   # degrees (0 = no sensor)
NARROW_FOV, WIDE_FOV = 60, 360                   # the two cases drawn as maps


def wrap(a):
    """Wrap an angle to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# EKF-SLAM
# --------------------------------------------------------------------------- #
class EKFSLAM:
    def __init__(self, pose0):
        self.mu = np.array(pose0, dtype=float)      # state mean
        self.P = np.zeros((3, 3))                   # initial pose is known
        self.index = {}                             # landmark id -> index in state
        self.R = np.diag([SIGMA_R ** 2, SIGMA_B ** 2])
        self.M = np.diag([SIGMA_V ** 2, SIGMA_W ** 2])

    # -- prediction (motion model) ----------------------------------------- #
    def predict(self, v, w, dt):
        th = self.mu[2]
        self.mu[0] += v * dt * math.cos(th)
        self.mu[1] += v * dt * math.sin(th)
        self.mu[2] = wrap(th + w * dt)

        Fx = np.array([[1, 0, -v * dt * math.sin(th)],
                       [0, 1, v * dt * math.cos(th)],
                       [0, 0, 1]])
        Fu = np.array([[dt * math.cos(th), 0],
                       [dt * math.sin(th), 0],
                       [0, dt]])
        self.P[:3, :3] = Fx @ self.P[:3, :3] @ Fx.T + Fu @ self.M @ Fu.T
        if self.P.shape[0] > 3:                     # robot-landmark correlations
            self.P[:3, 3:] = Fx @ self.P[:3, 3:]
            self.P[3:, :3] = self.P[:3, 3:].T

    # -- first sighting of a landmark: add it to the state ------------------ #
    def _add_landmark(self, lid, z):
        r, b = z
        x, y, th = self.mu[:3]
        ang = th + b
        lx, ly = x + r * math.cos(ang), y + r * math.sin(ang)

        Gr = np.array([[1, 0, -r * math.sin(ang)],
                       [0, 1, r * math.cos(ang)]])
        Gz = np.array([[math.cos(ang), -r * math.sin(ang)],
                       [math.sin(ang), r * math.cos(ang)]])
        n = len(self.mu)
        Pll = Gr @ self.P[:3, :3] @ Gr.T + Gz @ self.R @ Gz.T
        Plx = Gr @ self.P[:3, :]

        newP = np.zeros((n + 2, n + 2))
        newP[:n, :n] = self.P
        newP[n:, :n] = Plx
        newP[:n, n:] = Plx.T
        newP[n:, n:] = Pll
        self.P = newP
        self.mu = np.concatenate([self.mu, [lx, ly]])
        self.index[lid] = n

    # -- measurement update ------------------------------------------------- #
    def update(self, lid, z):
        if lid not in self.index:
            self._add_landmark(lid, z)
            return
        j = self.index[lid]
        x, y, th = self.mu[:3]
        dx, dy = self.mu[j] - x, self.mu[j + 1] - y
        q = dx * dx + dy * dy
        r = math.sqrt(q)
        z_hat = np.array([r, wrap(math.atan2(dy, dx) - th)])

        # Jacobian only has non-zero entries for the robot pose and this landmark
        cols = [0, 1, 2, j, j + 1]
        H = np.array([[-dx / r, -dy / r, 0, dx / r, dy / r],
                      [dy / q, -dx / q, -1, -dy / q, dx / q]])
        Pc = self.P[:, cols]
        S = H @ Pc[cols, :] @ H.T + self.R
        K = Pc @ H.T @ np.linalg.inv(S)

        innov = np.array([z[0] - z_hat[0], wrap(z[1] - z_hat[1])])
        self.mu = self.mu + K @ innov
        self.mu[2] = wrap(self.mu[2])
        self.P = self.P - K @ (H @ self.P[cols, :])
        self.P = 0.5 * (self.P + self.P.T)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def make_landmarks(n=N_LANDMARKS, seed=1):
    rng = np.random.default_rng(seed)
    rad = rng.uniform(3.0, 12.5, n)
    ang = rng.uniform(0, 2 * math.pi, n)
    return np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])


def sense(pose, landmarks, fov_deg, rng):
    """Noisy (range, bearing) to every landmark inside range and FOV."""
    obs = []
    if fov_deg <= 0:
        return obs
    half = math.radians(fov_deg) / 2
    for lid, (lx, ly) in enumerate(landmarks):
        dx, dy = lx - pose[0], ly - pose[1]
        r = math.hypot(dx, dy)
        if r > MAX_RANGE:
            continue
        b = wrap(math.atan2(dy, dx) - pose[2])
        if abs(b) > half:
            continue
        obs.append((lid, (r + rng.normal(0, SIGMA_R), wrap(b + rng.normal(0, SIGMA_B)))))
    return obs


def simulate(landmarks, fov_deg, seed):
    """One SLAM run. The true path depends only on `seed`, not on the FOV."""
    rng_motion = np.random.default_rng(seed)
    rng_sense = np.random.default_rng(seed + 10_000)

    pose = np.array([RADIUS, 0.0, math.pi / 2])      # true pose
    ekf = EKFSLAM(pose)
    w_cmd = V / RADIUS

    true_path, est_path, n_obs = [pose[:2].copy()], [ekf.mu[:2].copy()], 0
    for _ in range(STEPS):
        v_t = V + rng_motion.normal(0, SIGMA_V)       # what really happens
        w_t = w_cmd + rng_motion.normal(0, SIGMA_W)
        pose[0] += v_t * DT * math.cos(pose[2])
        pose[1] += v_t * DT * math.sin(pose[2])
        pose[2] = wrap(pose[2] + w_t * DT)

        ekf.predict(V, w_cmd, DT)                     # what the robot believes
        for lid, z in sense(pose, landmarks, fov_deg, rng_sense):
            ekf.update(lid, z)
            n_obs += 1

        true_path.append(pose[:2].copy())
        est_path.append(ekf.mu[:2].copy())

    tp, ep = np.array(true_path), np.array(est_path)
    lm_errs = [np.linalg.norm(ekf.mu[j:j + 2] - landmarks[lid]) for lid, j in ekf.index.items()]
    return dict(
        true_path=tp, est_path=ep, ekf=ekf,
        pos_rmse=float(np.sqrt(np.mean(np.sum((tp - ep) ** 2, axis=1)))),
        lm_err=float(np.mean(lm_errs)) if lm_errs else float("nan"),
        n_mapped=len(ekf.index),
        obs_per_step=n_obs / STEPS,
        final_sigma=float(math.sqrt(np.trace(ekf.P[:2, :2]))),
    )


def sweep(landmarks, runs):
    stats = {}
    for fov in FOV_LIST:
        res = [simulate(landmarks, fov, seed) for seed in range(runs)]
        stats[fov] = {k: np.array([r[k] for r in res])
                      for k in ["pos_rmse", "lm_err", "n_mapped", "obs_per_step", "final_sigma"]}
    return stats


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def cov_ellipse(ax, mean, cov, k=2.0, **kw):
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-12)
    angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(mean, 2 * k * math.sqrt(vals[1]), 2 * k * math.sqrt(vals[0]),
                         angle=angle, fill=False, **kw))


def draw_map(ax, landmarks, res, dead_reckoning, fov):
    ekf = res["ekf"]
    start = res["true_path"][0]
    # FOV illustration at the start pose (robot initially heads +y = 90 deg)
    ax.add_patch(Wedge(start, MAX_RANGE, 90 - fov / 2, 90 + fov / 2,
                       color="orange", alpha=0.25, label=f"Sensor FOV ({fov}°)"))
    ax.plot(res["true_path"][:, 0], res["true_path"][:, 1], "-", color="green", lw=2, label="True path")
    ax.plot(dead_reckoning["est_path"][:, 0], dead_reckoning["est_path"][:, 1], "--",
            color="gray", lw=1.5, label="Dead reckoning")
    ax.plot(res["est_path"][:, 0], res["est_path"][:, 1], "-", color="#1f77b4", lw=1.5, label="EKF-SLAM path")
    ax.scatter(landmarks[:, 0], landmarks[:, 1], marker="+", s=70, color="black", label="True landmarks")
    for lid, j in ekf.index.items():
        ax.scatter(*ekf.mu[j:j + 2], marker="x", s=35, color="#d62728",
                   label="Estimated landmarks" if lid == min(ekf.index) else None)
        cov_ellipse(ax, ekf.mu[j:j + 2], ekf.P[j:j + 2, j:j + 2], edgecolor="#d62728", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"FOV {fov}°:  {res['n_mapped']}/{len(landmarks)} landmarks mapped,\n"
                 f"position RMSE {res['pos_rmse']:.2f} m, map error {res['lm_err']:.2f} m", fontsize=10)
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)


def save_figures(landmarks, stats, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    dead = simulate(landmarks, 0, seed=0)

    for name, fov in [("fig_2_1_map_narrow_fov.png", NARROW_FOV), ("fig_2_2_map_wide_fov.png", WIDE_FOV)]:
        res = simulate(landmarks, fov, seed=0)
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        draw_map(ax, landmarks, res, dead, fov)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=150)

    # Fig 2.3: error vs FOV
    x = np.array(FOV_LIST)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    m = np.array([stats[f]["pos_rmse"].mean() for f in FOV_LIST])
    s = np.array([stats[f]["pos_rmse"].std() for f in FOV_LIST])
    axs[0].errorbar(x, m, yerr=s, marker="o", capsize=3, color="#1f77b4")
    axs[0].set_title("Robot position RMSE")
    axs[0].set_ylabel("metres")

    xs = [f for f in FOV_LIST if f > 0]
    m = np.array([stats[f]["lm_err"].mean() for f in xs])
    s = np.array([stats[f]["lm_err"].std() for f in xs])
    axs[1].errorbar(xs, m, yerr=s, marker="o", capsize=3, color="#d62728")
    axs[1].set_title("Mean landmark (map) error")
    axs[1].set_ylabel("metres")

    axs[2].bar([str(f) for f in FOV_LIST], [stats[f]["obs_per_step"].mean() for f in FOV_LIST], color="orange")
    axs[2].set_title("Observations per time step")

    for a in axs:
        a.set_xlabel("Field of view [deg]  (0 = no sensor)")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_2_3_error_vs_fov.png"), dpi=150)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    parser.add_argument("--out", default="results", help="output folder for figures")
    parser.add_argument("--runs", type=int, default=10, help="Monte-Carlo runs per FOV")
    args = parser.parse_args()

    landmarks = make_landmarks()
    print(f"Running {len(FOV_LIST)} FOV settings x {args.runs} runs "
          f"({STEPS} steps each, {N_LANDMARKS} landmarks)...")
    stats = sweep(landmarks, args.runs)

    print(f"\n{'FOV':>5} {'Pos RMSE [m]':>16} {'Map err [m]':>14} {'Mapped':>8} {'Obs/step':>9} {'Final sigma':>12}")
    for fov in FOV_LIST:
        st = stats[fov]
        lm = "-" if fov == 0 else f"{st['lm_err'].mean():.2f}±{st['lm_err'].std():.2f}"
        print(f"{fov:>5} {st['pos_rmse'].mean():>9.2f}±{st['pos_rmse'].std():<5.2f}"
              f"{lm:>14} {st['n_mapped'].mean():>8.1f} {st['obs_per_step'].mean():>9.2f}"
              f"{st['final_sigma'].mean():>12.2f}")

    save_figures(landmarks, stats, args.out)
    print(f"\nFigures saved in: {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()