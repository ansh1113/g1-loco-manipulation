# G1 loco-manipulation

A simulated Unitree G1 humanoid picks up objects, carries them around obstacles and sets them
down. It climbs stairs it only sees through its own depth camera, catches itself when shoved,
and does all of this on robots whose sensors, motors and masses are randomly wrong. It is
classical, model-based control in one closed loop, benchmarked against Unitree's pretrained
reinforcement-learning walking policy.

### Pick up, carry, set down

![The G1 delivers a can, shown with its depth camera, height map, foot loads and balance](docs/media/delivery.gif)

*Left: the simulation. Right: what the robot sees through its depth camera, and the map and steps
it makes from that. Below: the load on each foot and its balance, live.*
[Full video](docs/media/delivery.mp4)

### Stairs, seen only by its camera

![The G1 climbs stairs that it only knows from its depth camera](docs/media/course.gif)

[Full video](docs/media/course.mp4)

### Ramps, loose stones and soft ground

![Three imperfect robots cross a ramp, loose stones and a soft patch](docs/media/grounds.gif)

The robot sees the shape of the ground with its camera, but it has to feel through its feet that
the green patch gives way. It succeeded in 142 of 144 benchmark runs
([results](#crossing-ramps-stones-and-soft-ground)). Full videos with the robot's own view:
[ramp](docs/media/ramp.mp4), [loose stones](docs/media/stones.mp4),
[soft ground](docs/media/soft.mp4), or [all three side by side](docs/media/grounds.mp4).

**New here? [Scenes and robots](docs/SCENES.md)** shows the test scenes, the random robots and how
to read these videos.

### Shoved while walking

![Three shoves on this project and on Unitree's RL policy, with the footsteps seen from above](docs/media/push_recovery.gif)

*Same shove, same moment, two controllers. Grey outlines are the steps the robot had planned, coloured
ones where it really stepped to catch itself. The third shove is one it does not survive.*
[All seven shoves](docs/media/push_recovery.mp4)

Why it works: the robot moves its next footstep and takes it sooner. Without that, it falls.

| Same shove, fixed footsteps: falls | Same shove, adapts step position and timing: recovers |
|:---:|:---:|
| ![Falls](docs/media/push_mpc.gif) | ![Recovers](docs/media/push_full.gif) |

### Reach targets between obstacles

![The G1 walks between obstacles and touches two green points](docs/media/mission.gif)

[Full video](docs/media/mission.mp4)

## Results

Measured in MuJoCo with the full 29-joint model, on 24 scenes and 24 random robots (seeds 7000 to
7023) that were never used for tuning or debugging. Raw numbers are in [`results/`](results).

| Everything together | Succeeded | Falls |
|---|---:|---:|
| Deliveries, stairs, slabs and cluttered missions | **191 / 192** | 1 |
| Ramps, loose stones and soft ground | **142 / 144** | 2 |

### Deliveries

Random object (0.2 to 0.6 kg), stand heights and clutter, 24 scenes per row:

| Robot | Picked up | Delivered upright | Falls | Placement error (median) |
|---|---:|---:|---:|---:|
| Ideal | **24 / 24** | **24 / 24** | 0 | 6 mm |
| Random imperfect robots | **24 / 24** | **24 / 24** | 0 | 13 mm |
| Random imperfect robots, obstacles found by camera | **24 / 24** | **24 / 24** | 0 | 12 mm |

"Imperfect" means noisy and delayed sensors, laggy motors, an estimated state, and wrong
masses, balance point, motor strength and friction. The controller is not told which robot it
got. The full list is in [`docs/DESIGN.md`](docs/DESIGN.md).

### Stairs and uneven slabs

Random courses with stair risers of 3 to 8 cm or slabs up to 6 cm high. The robot knows them only
from its own depth camera.

| Robot | Courses completed | Falls |
|---|---:|---:|
| Ideal | **24 / 24** | 0 |
| Random imperfect robots | **23 / 24** | 1 |

### Crossing ramps, stones and soft ground

Walk across, then touch a point behind it. Ramps go up and down at 5 to 12 degrees, 60 loose stones
are 1 to 3 cm high, and feet sink 3 to 17 mm into the soft patches. The robot is not told that the
ground is soft.

| Ground | Ideal robot | Random imperfect robots |
|---|---:|---:|
| Ramps | **24 / 24** | **24 / 24** |
| Loose stones | **24 / 24** | **24 / 24** |
| Soft ground | **24 / 24** | **22 / 24** |

Both failures are falls.

### Reach and walk

Random missions with 2 targets to touch and 6 obstacles each:

| Robot | Missions completed | Targets touched | Falls | Palm error (median) |
|---|---:|---:|---:|---:|
| Ideal | **24 / 24** | **48 / 48** | 0 | 3.9 mm |
| Random imperfect robots | **24 / 24** | **48 / 48** | 0 | 7.4 mm |
| Random imperfect robots, obstacles found by camera | **24 / 24** | **48 / 48** | 0 | 7.0 mm |

| 2 m walk, ideal robot | |
|---|---|
| Speed | 0.31 m/s average, including start and stop |
| Final position error | 9 mm |
| Centre-of-mass tracking error | 10 mm RMS |
| Peak joint torque | 80 % of the limit |
| Simulation speed | 0.7 to 1.2× real time on one core of a cloud machine |

### Push recovery, against RL

![Share of pushes survived by impulse for five controllers](docs/media/push_recovery.png)

| Pushes survived (64 per cell) | 5 N·s | 10 N·s | 15 N·s | 20 N·s |
|---|---:|---:|---:|---:|
| ZMP preview only | 27 % | 12 % | 0 % | 0 % |
| MPC, fixed steps | 13 % | 0 % | 0 % | 0 % |
| + step position | 100 % | 94 % | 73 % | 34 % |
| **+ step timing (this project)** | **100 %** | **100 %** | **92 %** | **86 %** |
| Unitree pretrained RL policy | 100 % | 98 % | 92 % | 91 % |
| *On random imperfect robots:* | | | | |
| **This project** | **100 %** | **100 %** | **84 %** | **67 %** |
| Unitree pretrained RL policy | 100 % | 100 % | 94 % | 89 % |

- **Stepping is what saves the robot.** Feedback on the ZMP alone runs out of foot to push
  against. Choosing where to step helps most, and choosing when adds up to 52 points.
- **On the ideal robot it is close to the RL policy**, whose training config includes random
  pushes: equal at 15 N·s and 3 shoves of 64 behind at 20 N·s. On imperfect robots the RL policy
  is ahead at 15 N·s and clearly ahead at 20 N·s. Part of the small gap comes from the solid
  soles used here ([why](docs/DESIGN.md#changes-to-the-simulated-robot)): with the original
  four-point feet the RL policy survived 95 % at 20 N·s, not 91 %.
- **The remaining weak spot is a hard sideways shove.** At 20 N·s it survives 7 of 16 shoves
  straight to the left or right, and all 48 in the other directions.

How to read this: the pushes cover 8 directions and 8 moments of a full stride, so both legs
are tested. Gains were tuned on separate pushes and on the full controller only, so the
ablations could improve with their own tuning. The RL policy drives only the 12 leg joints and
follows a velocity command rather than footsteps.

![Missions, terrain and delivery scenes](docs/media/scenes.png)

*The first four benchmark scenes of each kind.*

## Run it

```bash
pip install -e ".[viz,dev]"
g1loco mission                      # demo scene
g1loco mission --seed 7             # random scene
g1loco deliver --seed 1 --realistic  # pick up, carry, set down; --camera to find obstacles
g1loco course --seed 4 --realistic   # stairs, seen by the camera only
g1loco course --ground soft --realistic  # or ramp, or stones
g1loco push --impulse 12 --direction 90 --mode full
g1loco push --impulse 12 --direction 90 --mode mpc
g1loco bench delivery               # one benchmark; without a name, all of them
pytest -n auto
```

Add `--video out.mp4` to any command except `bench`, or `--dashboard out.mp4` to `course` and
`deliver` for the view with camera, map and live data. On a machine without a display, set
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
| Stairs, slabs, ramps | Depth camera, height map, A* over footholds, replanning in mid-stride | [`perception.py`](src/g1loco/perception.py), [`planning/terrain.py`](src/g1loco/planning/terrain.py) |
| Soft ground | Feels how far each foot sinks under load, then balances more by stepping | [`walking/softness.py`](src/g1loco/walking/softness.py) |
| Grasping | Three-finger Dex3 hands, grip check, object kept upright by sight | [`hands.py`](src/g1loco/hands.py), [`delivery.py`](src/g1loco/delivery.py) |
| Imperfect robots | Randomised hardware, state estimation, delay compensation | [`realism.py`](src/g1loco/realism.py), [`estimator.py`](src/g1loco/estimator.py) |
| RL baseline | Unitree's LSTM policy, reimplemented in NumPy | [`rl.py`](src/g1loco/rl.py) |

[`docs/DESIGN.md`](docs/DESIGN.md) explains the choices.

## Limits

- **Not tested on hardware.** Noise, delays, motor lag and model errors are simulated, but motor
  heat, flexing parts, real camera artefacts and safety systems are not.
- **A hard shove among obstacles can still knock it over.** The shove benchmark is on open ground.
  With low obstacles close by, the best spot to catch itself on may be taken.
- **Imperfect robots still fall now and then** on stairs (1 of 24) and on soft ground (2 of 24).
- **No sand, mud or steep hills.** Ramps are tested up to 12 degrees, stones up to 3 cm high, and
  soft ground up to 17 mm of sinking. On softer ground it falls more often.
- **Simple objects.** It grasps upright cylinders on clear stands. Their position is given with
  5 mm noise, not recognised from camera images.

## Origins and credits

This is a from-scratch rebuild of the ideas in
[humanoid-motion-planning](https://github.com/ansh1113/humanoid-motion-planning): A* footsteps,
ZMP stability, whole-body control and RL, joined into one closed-loop system.

- G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause.
- RL policy: [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), BSD-3-Clause.
- Methods: Kajita et al. 2003 (ZMP preview), Herdt et al. 2010 (walking MPC with automatic
  footsteps), Khadiv et al. 2016 (step-timing adaptation).

Code is MIT licensed. The bundled model and policy keep their own licences.
