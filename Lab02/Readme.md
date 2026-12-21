# Lab 2: SLAM with Variable Field of View

EKF-SLAM for a robot that drives two laps around a circle in a field of 30
unknown landmarks. A range-bearing sensor (6 m range) sees a landmark only if
it is inside the sensor's field of view (FOV). The experiment is repeated for
FOV = 0°, 30°, 60°, 90°, 120°, 180°, 270° and 360° (0° = no sensor, i.e. dead
reckoning), with 10 random runs per setting, to see how the FOV affects
position and map accuracy.

## How to run

    pip install numpy matplotlib
    python Slam_Fov.py

Options:

    python Slam_Fov.py --no-show    # save figures without opening windows
    python Slam_Fov.py --runs 20    # more runs per FOV

Landmark IDs are known, so there is no data-association step.

## Results (saved in the results/ folder)

- `fig_2_1_map_narrow_fov.png`: map with a 60° FOV (18/30 landmarks mapped)
- `fig_2_2_map_wide_fov.png`: map with a 360° FOV (30/30 landmarks mapped)
- `fig_2_3_error_vs_fov.png`: position error, map error and observations per
  step against FOV (mean of 10 runs)

| FOV | Position RMSE (m) | Map error (m) | Landmarks mapped |
|---|---|---|---|
| 0° (no sensor) | 2.25 | - | 0 |
| 60° | 1.02 | 0.65 | 18.5 |
| 120° | 0.48 | 0.27 | 28.3 |
| 360° | 0.18 | 0.15 | 30 |

A wider FOV gives more observations per step and lowers both errors, with
diminishing returns beyond about 120°.