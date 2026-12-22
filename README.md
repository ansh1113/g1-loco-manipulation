# G1 loco-manipulation

A simulated Unitree G1 humanoid plans its footsteps around obstacles, walks there with
torque-controlled dynamic balance, catches itself when shoved, and touches targets with its
palm. It is all classical, model-based control in one closed loop, benchmarked against
Unitree's pretrained reinforcement-learning walking policy.

![The G1 walking around obstacles and touching two targets](docs/media/mission.gif)

| Same shove: 12 N·s to the left | |
|:---:|:---:|
| ![Falls](docs/media/push_mpc.gif) | ![Recovers](docs/media/push_full.gif) |
| MPC with fixed footsteps: falls | MPC that also adapts step position and timing: recovers |

## Results

Measured in MuJoCo with the full 29-joint model. Raw numbers are in [`results/`](results).

| Random missions (2 targets, 6 obstacles each) | |
|---|---|
| Missions completed | **24 / 24** |
| Targets touched | **48 / 48** |
| Falls | **0** in 531 planned footsteps |
| Palm error at the target | 3.8 mm median, 5.2 mm worst |

| 2 m walk | |
|---|---|
| Speed | 0.31 m/s average, including start and stop |
| Final position error | 9 mm |
| Centre-of-mass tracking error | 10 mm RMS |
| Peak joint torque | 80 % of the limit |
| Simulation speed | 2× real time on one CPU core |

### Push recovery, against RL

![Share of pushes survived by impulse for five controllers](docs/media/push_recovery.png)

| Pushes survived (64 per cell) | 5 N·s | 10 N·s | 15 N·s | 20 N·s |
|---|---:|---:|---:|---:|
| ZMP preview only | 27 % | 11 % | 0 % | 0 % |
| MPC, fixed steps | 13 % | 0 % | 0 % | 0 % |
| + step position | 100 % | 94 % | 69 % | 34 % |
| **+ step timing (this project)** | **100 %** | **100 %** | **95 %** | **78 %** |
| Unitree pretrained RL policy | 100 % | 100 % | 98 % | 95 % |

- **Stepping is what saves the robot.** Feedback on the ZMP alone runs out of foot to push
  against. Choosing where to step helps most, and choosing when adds up to 44 points.
- **Up to 15 N·s it nearly matches the RL policy**, whose training config includes random
  pushes. At 20 N·s the RL policy is still clearly ahead.
- **The remaining weak spot is a hard sideways shove.** At 20 N·s it survives 5 of 16 shoves
  straight to the left or right, and 45 of 48 in all other directions.

How to read this: the pushes cover 8 directions and 8 moments of a full stride, so both legs
are tested. Gains were tuned on separate pushes and on the full controller only, so the
ablations could improve with their own tuning. The random missions use seeds 200-223, which
were never used for tuning or debugging. The RL policy drives only the 12 leg joints and
follows a velocity command rather than footsteps.

## Run it

```bash
pip install -e ".[viz,dev]"
g1loco mission                      # demo scene
g1loco mission --seed 7             # random scene
g1loco push --impulse 12 --direction 90 --mode full
g1loco push --impulse 12 --direction 90 --mode mpc
g1loco bench                        # every number above, about 20 min on 4 cores
pytest -n auto
```

Add `--video out.mp4` to `mission`, `walk` or `push`. On a machine without a display, set
`MUJOCO_GL=egl`.

## How it works

![Centre of mass and ZMP during a walk](docs/media/walk_zmp.png)

| Layer | Method | Code |
|---|---|---|
| Footsteps | A* over foot poses, admissible heuristic, swept-foot collision checks | [`planning/footsteps.py`](src/g1loco/planning/footsteps.py) |
| Reference motion | ZMP preview control on the linear inverted pendulum | [`walking/preview.py`](src/g1loco/walking/preview.py) |
| Balance, 100 Hz | MPC over ZMP and footholds, plus step-timing adaptation | [`walking/mpc.py`](src/g1loco/walking/mpc.py), [`timing.py`](src/g1loco/walking/timing.py) |
| Whole body, 500 Hz | Inverse-dynamics QP: friction, torque limits, 29 joint torques | [`control/wbc.py`](src/g1loco/control/wbc.py) |
| Reaching | Stance selection, minimum-jerk palm path, integral correction | [`mission.py`](src/g1loco/mission.py) |
| RL baseline | Unitree's LSTM policy, reimplemented in NumPy | [`rl.py`](src/g1loco/rl.py) |

[`docs/DESIGN.md`](docs/DESIGN.md) explains the choices.

## Limits

- Simulation only. The controller reads the true state, with no sensor noise, delay or motor
  dynamics, so it is not ready for a real robot.
- Flat ground and known obstacles.
- "Manipulation" here means touching a point with the palm. There is no grasping.

## Origins and credits

This is a from-scratch rebuild of the ideas in
[humanoid-motion-planning](https://github.com/ansh1113/humanoid-motion-planning): A* footsteps,
ZMP stability, whole-body control and RL, joined into one closed-loop system.

- G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause.
- RL policy: [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), BSD-3-Clause.
- Methods: Kajita et al. 2003 (ZMP preview), Herdt et al. 2010 (walking MPC with automatic
  footsteps), Khadiv et al. 2016 (step-timing adaptation).

Code is MIT licensed. The bundled model and policy keep their own licences.
